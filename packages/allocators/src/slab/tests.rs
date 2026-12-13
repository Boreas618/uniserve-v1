//! The slab allocator through its interface, over a test base that states the arena, the pages
//! it holds and the request records.

use hlse::allocator::{Allocator, Arena, Demand, Location, Medium, Page, Room, Vacancy};
use hlse::request::{Request, RequestId};
use hlse_testing::{Base, Record};

use super::Slabs;

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;
const SLAB: u64 = 2 * MIB;

/// A base whose host has one device arena of `slabs` slabs.
fn base(slabs: u64) -> Base {
    let mut base = Base::default();
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: slabs * SLAB,
        pages: Vec::new(),
        granularity: SLAB,
        fenced: Vec::new(),
    });
    base
}

/// A required page of `bytes` of request `request`'s context `context`, read at 256 bytes.
fn demand(request: u64, context: usize, bytes: u64, position: u32) -> Demand {
    Demand {
        request: Request::new(RequestId(request), None),
        context,
        arena: 0,
        bytes,
        align: 256,
        position,
        optional: false,
        copy_of: None,
    }
}

/// The run pages of `bytes` take in a fresh arena, as (slabs, slots), read from where pages
/// land: the first page of the size starts the first run at the arena's start; a 2 MiB page
/// asked next takes the first free slab after that run, so its offset is the run's span; and
/// further pages of the size fill the first run's slots side by side before the next one starts
/// past the 2 MiB page.
fn run_of(bytes: u64) -> (u64, u64) {
    let mut base = base(256);
    let mut slabs = Slabs::new(64);
    let mut demands = vec![demand(1, 0, bytes, 64), demand(1, 1, 2 * MIB, 64)];
    demands.extend((0..1100).map(|_| demand(1, 0, bytes, 64)));

    let offsets = base.run(|| slabs.allocate(&demands));

    let span = offsets[1].unwrap() / SLAB;
    let sized: Vec<Option<u64>> = [offsets[0]]
        .into_iter()
        .chain(offsets[2..].iter().copied())
        .collect();
    let slots = (0..sized.len())
        .find(|&slot| sized[slot] != Some(slot as u64 * bytes))
        .unwrap();
    assert_eq!(
        sized[slots],
        Some((span + 1) * SLAB),
        "the next run of {bytes}-byte pages starts after the 2 MiB page"
    );

    (span, slots as u64)
}

/// The bytes of a run of `span` slabs that its `slots` pages of `bytes` leave empty, over the
/// run's bytes, in percent to two decimals.
fn waste(bytes: u64, (span, slots): (u64, u64)) -> String {
    let run = span * SLAB;
    format!("{:.2}", (run - slots * bytes) as f64 / run as f64 * 100.0)
}

/// One attention layer's keys and values over 64 positions: `heads` heads of `dim`, BF16.
fn kv(heads: u64, dim: u64) -> u64 {
    2 * 64 * heads * dim * 2
}

/// A gated delta layer's state matrix of `value_heads` heads of 128 × 128 F32, and its
/// convolution window of the last 3 inputs of `2 × key_heads × 128 + value_heads × 128`
/// channels, BF16.
fn gated_delta(key_heads: u64, value_heads: u64) -> (u64, u64) {
    (
        value_heads * 128 * 128 * 4,
        3 * (2 * key_heads * 128 + value_heads * 128) * 2,
    )
}

/// The run of every page the models declare, from their configurations: each size's slabs,
/// slots and the share of the run's bytes its pages leave empty.
#[test]
fn every_models_pages_take_the_runs_their_sizes_allow() {
    // Qwen3-32B: 64 layers of 8 KV heads of 128, 64 pages of 256 KiB a block, one slab holding
    // eight without waste.
    assert_eq!(kv(8, 128), 256 * KIB);
    assert_eq!(run_of(kv(8, 128)), (1, 8));
    assert_eq!(waste(kv(8, 128), (1, 8)), "0.00");

    // Qwen3.5-4B: KV pages of 4 heads of 256, and 24 gated delta layers of 16 key and 32 value
    // heads: a matrix a slab, 42 windows a slab with 1.56% left.
    let (matrix, window) = gated_delta(16, 32);
    assert_eq!((kv(4, 256), matrix, window), (256 * KIB, 2 * MIB, 48 * KIB));
    assert_eq!(run_of(matrix), (1, 1));
    assert_eq!(waste(matrix, (1, 1)), "0.00");
    assert_eq!(run_of(window), (1, 42));
    assert_eq!(waste(window, (1, 42)), "1.56");

    // Qwen3.6-35B-A3B, with and without its MTP layer: KV pages of 2 heads of 256 and the same
    // gated delta state as Qwen3.5-4B.
    assert_eq!(kv(2, 256), 128 * KIB);
    assert_eq!(run_of(kv(2, 256)), (1, 16));
    assert_eq!(waste(kv(2, 256), (1, 16)), "0.00");

    // Qwen3.8-27B: 48 gated delta layers of 16 key and 48 value heads: three slabs hold two 3 MiB
    // matrices without waste, and a slab of 60 KiB windows leaves 0.39%.
    let (matrix, window) = gated_delta(16, 48);
    assert_eq!((matrix, window), (3 * MIB, 60 * KIB));
    assert_eq!(run_of(matrix), (3, 2));
    assert_eq!(waste(matrix, (3, 2)), "0.00");
    let windows = run_of(window);
    assert_eq!(windows.0, 1);
    assert_eq!(waste(window, windows), "0.39");

    // DeepSeek-V4.1: keys and values [1, 16] and index keys [1216] a position, BF16: a slab holds
    // 1024 pages of 2 KiB, three slabs 40 of 152 KiB with 1.04% left.
    let (keys, index) = (64 * 16 * 2, 64 * 1216 * 2);
    assert_eq!((keys, index), (2 * KIB, 152 * KIB));
    assert_eq!(run_of(keys), (1, 1024));
    assert_eq!(run_of(index), (3, 40));
    assert_eq!(waste(index, (3, 40)), "1.04");

    // MiniMax-H3: text features [5120] a prompt position (640 KiB a block), five slabs holding 16;
    // video latents F32 [24, 107 × 4032] a request (39.5 MiB), twenty slabs holding one with
    // 1.25% left.
    let (features, latents) = (64 * 5120 * 2, 24 * 107 * 4032 * 4);
    assert_eq!(features, 640 * KIB);
    assert_eq!(run_of(features), (5, 16));
    assert_eq!(waste(features, (5, 16)), "0.00");
    assert_eq!(run_of(latents), (20, 1));
    assert_eq!(waste(latents, (20, 1)), "1.25");

    // Every other page of these models finds a run too, which its pages leave at most 1/64
    // empty: the conditioning [5376] a prompt position and the audio latents F32 [64, 601] of
    // MiniMax-H3.
    for bytes in [64 * 5376 * 2, 64 * 601 * 4] {
        let (span, slots) = run_of(bytes);
        assert!(
            (span * SLAB - slots * bytes) * 64 <= span * SLAB,
            "{bytes}-byte pages"
        );
    }
}

/// An optional recurrent state's copy is kept at a multiple of the interval and at the position
/// a request ends at, and nowhere else; an optional copy of bytes held elsewhere is kept wherever
/// it lies; a required page always has its slot.
#[test]
fn recurrent_state_copies_are_kept_every_interval_and_at_a_requests_end() {
    let mut base = base(16);
    base.record(
        1,
        Record {
            pending: 40,
            ..Record::default()
        },
    );
    base.record(2, Record::default());
    let optional = |request, position, copy_of| Demand {
        optional: true,
        copy_of,
        ..demand(request, 1, 2 * MIB, position)
    };
    let host = Some(Location::Page(Page {
        arena: 1,
        offset: 0,
        bytes: 2 * MIB,
    }));
    let demands = [
        optional(1, 256, None),
        optional(1, 512, None),
        optional(1, 300, None),
        // Request 2 has nothing pending: position 300 is its last.
        optional(2, 300, None),
        optional(1, 100, host),
        Demand {
            optional: false,
            ..demand(1, 1, 2 * MIB, 300)
        },
    ];

    let offsets = base.run(|| Slabs::new(256).allocate(&demands));

    let kept: Vec<bool> = offsets.iter().map(Option::is_some).collect();
    assert_eq!(kept, [true, true, false, true, true, true]);
}

/// When a page finds no room, the window of slabs that holds the fewest live bytes gives its
/// pages to vacant slots of their size outside it, the fullest run first; once the base has
/// moved them and given their sources back, the page has the window.
#[test]
fn migrating_empties_the_window_that_holds_the_fewest_live_bytes() {
    let mut base = base(4);
    let mut slabs = Slabs::new(64);
    let kv = 128 * KIB;
    let fill: Vec<Demand> = (0..64).map(|_| demand(1, 0, kv, 64)).collect();
    let pages: Vec<Page> = base
        .run(|| slabs.allocate(&fill))
        .into_iter()
        .map(|offset| Page {
            arena: 0,
            offset: offset.unwrap(),
            bytes: kv,
        })
        .collect();
    assert_eq!(pages.last().unwrap().end(), 4 * SLAB, "four full slabs");

    // Slabs 0 to 3 keep 10, 3, 12 and 16 of their 16 pages.
    let kept = [10, 3, 12, 16];
    let leaving: Vec<Page> = pages
        .chunks(16)
        .zip(kept)
        .flat_map(|(slab, kept)| slab[kept..].to_vec())
        .collect();
    base.run(|| slabs.deallocate(&leaving));

    let state = [demand(2, 1, 2 * MIB, 64)];
    assert_eq!(base.run(|| slabs.allocate(&state)), [None]);
    let moves = base.run(|| slabs.migrate(&state));

    // Slab 1's three pages, in slot order, to the vacant slots of slab 2, the fullest run with
    // room.
    let sources: Vec<Page> = moves.iter().map(|planned| planned.page).collect();
    assert_eq!(sources, pages[16..19]);
    let targets: Vec<Location> = moves.iter().map(|planned| planned.to.clone()).collect();
    let vacant = pages[32 + 12..32 + 15].iter().copied().map(Location::Page);
    assert_eq!(targets, vacant.collect::<Vec<_>>());

    base.run(|| slabs.deallocate(&sources));
    assert_eq!(base.run(|| slabs.allocate(&state)), [Some(SLAB)]);
}

/// A page whose bytes its alignment does not divide takes a slot of its bytes rounded up to the
/// alignment, and a migration names it by the bytes the base holds it with, which the base
/// requires of a move: the index ring state of a multi-token-prediction layer, 8 keys of 128
/// BF16 values (2,048 bytes) and their 8 × 4 I32 positions padded to 256 bytes, read at 2,048.
#[test]
fn a_migration_names_each_page_by_the_bytes_it_was_placed_with() {
    let mut base = base(4);
    let mut slabs = Slabs::new(64);
    let ring = 2 * KIB + 256;
    let ring_demand = Demand {
        align: 2 * KIB,
        ..demand(1, 0, ring, 64)
    };
    let fill: Vec<Demand> = (0..4 * 512).map(|_| ring_demand.clone()).collect();
    let pages: Vec<Page> = base
        .run(|| slabs.allocate(&fill))
        .into_iter()
        .map(|offset| Page {
            arena: 0,
            offset: offset.unwrap(),
            bytes: ring,
        })
        .collect();
    assert!(
        pages.iter().all(|page| page.offset.is_multiple_of(2 * KIB)),
        "every page lies at its alignment"
    );

    // Slab 1 keeps three pages and slab 2 has room for them.
    let by_slab = |slab: u64| -> Vec<Page> {
        pages
            .iter()
            .copied()
            .filter(|page| page.offset / SLAB == slab)
            .collect()
    };
    let leaving: Vec<Page> = by_slab(1)[3..]
        .iter()
        .chain(&by_slab(2)[..8])
        .copied()
        .collect();
    base.run(|| slabs.deallocate(&leaving));

    let state = [demand(2, 1, 2 * MIB, 64)];
    assert_eq!(base.run(|| slabs.allocate(&state)), [None]);
    let moves = base.run(|| slabs.migrate(&state));

    let sources: Vec<Page> = moves.iter().map(|planned| planned.page).collect();
    assert_eq!(sources, by_slab(1)[..3]);
    for planned in &moves {
        let Location::Page(to) = &planned.to else {
            panic!("a move within the arena");
        };
        assert_eq!(to.bytes, ring, "the destination holds the page's bytes");
        assert_eq!(
            to.offset / SLAB,
            2,
            "the destination is a vacant slot of slab 2"
        );
        assert!(to.offset.is_multiple_of(2 * KIB));
    }

    base.run(|| slabs.deallocate(&sources));
    assert_eq!(base.run(|| slabs.allocate(&state)), [Some(SLAB)]);
}

/// An instance that takes over an arena places nothing over the pages the base holds there: a
/// held page where a run of its size would hold it joins that run, whose vacant slots fill first;
/// any other held page keeps its slab out of use until it leaves.
#[test]
fn an_instance_that_takes_over_places_nothing_over_held_pages() {
    let mut base = base(4);
    let kv = 128 * KIB;
    for slot in 0..5 {
        base.hold(Page {
            arena: 0,
            offset: slot * kv,
            bytes: kv,
        });
    }
    let foreign = Page {
        arena: 0,
        offset: 2 * SLAB + 1000,
        bytes: 100 * KIB,
    };
    base.hold(foreign);
    let mut slabs = Slabs::new(64);

    let fill: Vec<Demand> = (0..64).map(|_| demand(1, 0, kv, 64)).collect();
    let offsets = base.run(|| slabs.allocate(&fill));

    // Slab 0's eleven vacant slots, then slabs 1 and 3; slab 2 holds the foreign page.
    let expected: Vec<Option<u64>> = (5..16)
        .map(|slot| slot * kv)
        .chain((0..16).map(|slot| SLAB + slot * kv))
        .chain((0..16).map(|slot| 3 * SLAB + slot * kv))
        .map(Some)
        .chain(std::iter::repeat_n(None, 64 - 43))
        .collect();
    assert_eq!(offsets, expected);

    base.run(|| slabs.deallocate(&[foreign]));
    let more: Vec<Demand> = (0..16).map(|_| demand(1, 0, kv, 64)).collect();
    let offsets = base.run(|| slabs.allocate(&more));
    let slab2: Vec<Option<u64>> = (0..16).map(|slot| Some(2 * SLAB + slot * kv)).collect();
    assert_eq!(offsets, slab2);
}

/// An arena that grows after the allocator first placed in it, as a target's arena does after
/// an epoch switch, is placed in past its earlier end: the slabs it gained join it free.
#[test]
fn an_arena_that_grew_is_placed_in_past_its_earlier_end() {
    let mut base = base(2);
    let mut slabs = Slabs::new(64);
    let first =
        base.run(|| slabs.allocate(&[demand(1, 0, 2 * MIB, 64), demand(1, 0, 2 * MIB, 64)]));
    assert_eq!(first, [Some(0), Some(SLAB)]);
    let full = base.run(|| slabs.allocate(&[demand(1, 0, 2 * MIB, 64)]));
    assert_eq!(full, [None], "two slabs hold two pages");

    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 4 * SLAB,
        pages: Vec::new(),
        granularity: SLAB,
        fenced: Vec::new(),
    });
    let grown =
        base.run(|| slabs.allocate(&[demand(1, 0, 2 * MIB, 64), demand(1, 0, 2 * MIB, 64)]));
    assert_eq!(grown, [Some(2 * SLAB), Some(3 * SLAB)]);
}

/// An arena whose bytes end before pages the base still holds, as while the base waits for the
/// pages past a lower quota to leave, places nothing past its end: not in a free slab there, nor
/// in a vacant slot of a run there. Once the arena takes its bytes back, the slabs past the end
/// are placed in again, except over the pages still held there.
#[test]
fn an_arena_that_ends_before_held_pages_places_nothing_past_its_end() {
    let mut base = base(4);
    let mut slabs = Slabs::new(64);
    let kv = 128 * KIB;

    // Slab 3 holds a run of one page, slab 2 a whole one; slabs 0 and 1 are full.
    let fill: Vec<Demand> = (0..49).map(|_| demand(1, 0, kv, 64)).collect();
    let placed = base.run(|| slabs.allocate(&fill));
    assert!(placed.iter().all(Option::is_some));
    let last = placed[48].unwrap();
    assert_eq!(last, 3 * SLAB);
    let freed: Vec<Page> = placed[..16]
        .iter()
        .map(|offset| Page {
            arena: 0,
            offset: offset.unwrap(),
            bytes: kv,
        })
        .collect();
    base.run(|| slabs.deallocate(&freed));

    // The arena ends after two slabs: only slab 0's freed slots take pages.
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 2 * SLAB,
        pages: Vec::new(),
        granularity: SLAB,
        fenced: Vec::new(),
    });
    let bounded: Vec<Demand> = (0..20).map(|_| demand(2, 0, kv, 64)).collect();
    let offsets = base.run(|| slabs.allocate(&bounded));
    let expected: Vec<Option<u64>> = (0..16)
        .map(|slot| Some(slot * kv))
        .chain(std::iter::repeat_n(None, 4))
        .collect();
    assert_eq!(offsets, expected);

    // Taken back, the arena places in slab 3's vacant slots again, around its held page.
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 4 * SLAB,
        pages: Vec::new(),
        granularity: SLAB,
        fenced: Vec::new(),
    });
    let offsets = base.run(|| slabs.allocate(&[demand(3, 0, kv, 64)]));
    assert_eq!(offsets, [Some(3 * SLAB + kv)]);
}

/// The room an allocator states for a size is the count of its pages `allocate` places next
/// without a move, at most what was asked: vacant slots of the size's runs and every window of
/// free slabs its run spans, but not bytes freed in runs of another size. Qwen3.6-35B-A3B's
/// sizes: a KV page of 720,896 bytes (23 to a run of 8 slabs) and a gated delta checkpoint page
/// of 16,097,280 bytes (4 to a run of 31 slabs), in an arena of 64 slabs.
#[test]
fn room_counts_the_pages_allocate_places_without_a_move() {
    let mut base = base(64);
    let mut slabs = Slabs::new(64);
    let (kv, state) = (720_896, 16_097_280);
    let room = |slabs: &mut Slabs, base: &mut Base, bytes: u64| {
        let asked = Room {
            arena: 0,
            bytes,
            align: 256,
            enough: 1_000,
        };
        base.run(|| slabs.room(&[asked]))[0].now
    };

    // Four KV runs (32 slabs) hold 92 pages; the 32 free slabs hold one checkpoint run.
    let fill: Vec<Demand> = (0..92).map(|_| demand(1, 0, kv, 64)).collect();
    let pages: Vec<Page> = base
        .run(|| slabs.allocate(&fill))
        .into_iter()
        .map(|offset| Page {
            arena: 0,
            offset: offset.unwrap(),
            bytes: kv,
        })
        .collect();
    assert_eq!(room(&mut slabs, &mut base, state), 4);
    assert_eq!(room(&mut slabs, &mut base, kv), 4 * 23);

    // Half of each KV run leaves: their slots take KV pages, never a checkpoint page.
    let leaving: Vec<Page> = pages
        .chunks(23)
        .flat_map(|run| run[..12].to_vec())
        .collect();
    base.run(|| slabs.deallocate(&leaving));
    assert_eq!(room(&mut slabs, &mut base, state), 4);
    assert_eq!(room(&mut slabs, &mut base, kv), 48 + 4 * 23);

    // `allocate` places exactly the stated room of each size, and nothing past it.
    for (bytes, request) in [(state, 2), (kv, 3)] {
        let stated = room(&mut slabs, &mut base, bytes) as usize;
        let asked: Vec<Demand> = (0..=stated)
            .map(|_| demand(request, 0, bytes, 64))
            .collect();
        let placed = base.run(|| slabs.allocate(&asked));
        assert_eq!(
            placed.iter().filter(|offset| offset.is_some()).count(),
            stated
        );
        assert_eq!(room(&mut slabs, &mut base, bytes), 0);
    }
}

/// Qwen3.6-35B-A3B's pages on a rank of tensor parallelism 4: a KV page of 655,360 bytes, a
/// short convolution page of 65,536 bytes and a gated delta checkpoint page of 16,097,280 bytes,
/// the arena's largest.
const KV: u64 = 655_360;
const CONV: u64 = 65_536;
const CHECKPOINT: u64 = 16_097_280;

/// The bytes of a cell of an arena of Qwen3.6's pages: the 31 slabs the checkpoint's run takes
/// alone, which the KV and convolution pages divide to within 1/64.
const CELL: u64 = 31 * SLAB;

/// A base whose host has one device arena of `cells` cells of Qwen3.6's three page sizes, and
/// slabs short of one more past them.
fn celled(cells: u64) -> Base {
    let mut base = Base::default();
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: cells * CELL + 30 * SLAB,
        pages: vec![(KV, 256), (CONV, 256), (CHECKPOINT, 256)],
        granularity: SLAB,
        fenced: Vec::new(),
    });
    base
}

/// The room of `bytes` pages, now and once the allocator's moves ended.
fn fit(slabs: &mut Slabs, base: &mut Base, bytes: u64) -> (u64, u64) {
    let asked = Room {
        arena: 0,
        bytes,
        align: 256,
        enough: 10_000,
    };
    let fit = base.run(|| slabs.room(&[asked]))[0];
    (fit.now, fit.after_moves)
}

/// Places `count` pages of `bytes`, every one of which finds room.
fn place(slabs: &mut Slabs, base: &mut Base, bytes: u64, count: usize) -> Vec<Page> {
    let demands: Vec<Demand> = (0..count).map(|_| demand(1, 0, bytes, 64)).collect();
    base.run(|| slabs.allocate(&demands))
        .into_iter()
        .map(|offset| Page {
            arena: 0,
            offset: offset.expect("the page finds room"),
            bytes,
        })
        .collect()
}

/// Every offset the allocator answers is a multiple of its page's alignment. A KV page at the
/// 128 KiB the engine states for it (the largest power of two dividing its bytes) takes slots
/// that all start aligned, as a cell of 31 slabs is a multiple of it; at an alignment of its own
/// 640 KiB, which does not divide the cell, a run's slots cannot all start aligned, so the page
/// is left unplaced and no room is counted for it.
#[test]
fn every_offset_answered_is_a_multiple_of_its_pages_alignment() {
    let mut base = celled(3);
    let mut slabs = Slabs::new(64);
    let at = |align| Demand {
        align,
        ..demand(1, 0, KV, 64)
    };

    let aligned: Vec<Demand> = (0..2 * 99).map(|_| at(128 * KIB)).collect();
    for offset in base.run(|| slabs.allocate(&aligned)) {
        let offset = offset.expect("a page at a power-of-two alignment finds room");
        assert_eq!(offset % (128 * KIB), 0);
    }

    let own = Room {
        arena: 0,
        bytes: KV,
        align: KV,
        enough: 10,
    };
    let fit = base.run(|| slabs.room(&[own]))[0];
    assert_eq!((fit.now, fit.after_moves), (0, 0));
    assert_eq!(base.run(|| slabs.allocate(&[at(KV)])), [None]);
}

/// Every size's run is one cell of the arena's largest page, within 1/64 of it: 99 KV pages
/// (128 KiB left), 992 convolution pages (none left) and 4 checkpoint pages (608 KiB left), each
/// run starting where a cell starts; the slabs past the last whole cell take no page.
#[test]
fn every_run_is_a_cell_of_the_arenas_largest_page() {
    let mut base = celled(3);
    let mut slabs = Slabs::new(64);

    let kv = place(&mut slabs, &mut base, KV, 99);
    let conv = place(&mut slabs, &mut base, CONV, 992);
    let state = place(&mut slabs, &mut base, CHECKPOINT, 4);
    for (pages, cell) in [(&kv, 0), (&conv, 1), (&state, 2)] {
        assert!(
            pages
                .iter()
                .all(|page| page.offset / CELL == cell && page.end() <= (cell + 1) * CELL),
            "every page of a size lies in its run's cell {cell}"
        );
    }
    for (bytes, slots) in [(KV, 99), (CONV, 992), (CHECKPOINT, 4)] {
        assert!(
            (CELL - slots * bytes) * 64 <= CELL,
            "a run of {bytes}-byte pages wastes at most 1/64"
        );
    }

    // The arena is full: the 30 slabs past the third cell hold no run.
    let more = [
        demand(2, 0, KV, 64),
        demand(2, 1, CONV, 64),
        demand(2, 2, CHECKPOINT, 64),
    ];
    assert_eq!(base.run(|| slabs.allocate(&more)), [None, None, None]);
}

/// A size short of room is given cells of other sizes: `room` counts, beside what is placed
/// now, a cell for every run's worth of vacant slots another one-cell size has, and the next
/// `migrate` with nothing unplaced moves the live pages of the emptiest such run to vacant
/// slots of their size elsewhere. While the moves are in flight the run takes no page; once the
/// base gave their sources back its cell takes the short size's run.
#[test]
fn a_size_short_of_room_is_given_the_cells_a_compaction_empties() {
    let mut base = celled(4);
    let mut slabs = Slabs::new(64);
    let pages = place(&mut slabs, &mut base, KV, 4 * 99);

    // Cells 0 to 3 keep 50, 10, 60 and 99 of their 99 KV pages: 49 + 89 + 39 vacant slots fill
    // one run, so one cell can be emptied.
    let kept = [50, 10, 60, 99];
    let leaving: Vec<Page> = pages
        .chunks(99)
        .zip(kept)
        .flat_map(|(cell, kept)| cell[kept..].to_vec())
        .collect();
    base.run(|| slabs.deallocate(&leaving));
    assert_eq!(fit(&mut slabs, &mut base, KV).0, 49 + 89 + 39);
    // The last `room` states the sizes short of room: the checkpoint's.
    assert_eq!(fit(&mut slabs, &mut base, CHECKPOINT), (0, 4));

    // Cell 1's ten pages move to the fullest runs' vacant slots, outside it.
    let moves = base.run(|| slabs.migrate(&[]));
    let sources: Vec<Page> = moves.iter().map(|planned| planned.page).collect();
    assert_eq!(sources, pages[99..109]);
    for planned in &moves {
        let Location::Page(to) = &planned.to else {
            panic!("a move within the arena");
        };
        assert_ne!(
            to.offset / CELL,
            1,
            "a destination lies outside the emptied cell"
        );
        assert_eq!(to.bytes, KV);
    }

    // In flight, the cell takes no page and counts as room once the moves end.
    assert_eq!(fit(&mut slabs, &mut base, CHECKPOINT), (0, 4));
    assert!(
        base.run(|| slabs.migrate(&[])).is_empty(),
        "a cell emptying is not emptied again"
    );
    let kv_now = fit(&mut slabs, &mut base, KV).0;
    let filled = place(&mut slabs, &mut base, KV, kv_now as usize);
    assert!(filled.iter().all(|page| page.offset / CELL != 1));

    base.run(|| slabs.deallocate(&sources));
    let state = [demand(2, 1, CHECKPOINT, 64)];
    assert_eq!(base.run(|| slabs.allocate(&state)), [Some(CELL)]);
}

/// The vacancy of each size states where its arena's free memory lies: free cells, which a run of
/// any size takes, apart from the vacant slots of the size's own runs, which only its pages take;
/// and the cells a compaction is emptying apart from both. Asking it places and moves nothing,
/// so the room counted after it is the room counted before.
#[test]
fn vacancy_states_free_cells_apart_from_each_sizes_vacant_slots() {
    let mut base = celled(4);
    let mut slabs = Slabs::new(64);
    let sizes = [(0, KV, 256), (0, CHECKPOINT, 256), (1, KV, 256)];
    let pages = place(&mut slabs, &mut base, KV, 4 * 99);

    // Cells 0 to 3 keep 50, 10, 60 and 99 of their 99 KV pages: no cell is free, and the KV
    // runs hold 49 + 89 + 39 vacant slots, which no checkpoint page takes.
    let leaving: Vec<Page> = pages
        .chunks(99)
        .zip([50, 10, 60, 99])
        .flat_map(|(cell, kept)| cell[kept..].to_vec())
        .collect();
    base.run(|| slabs.deallocate(&leaving));
    let room = fit(&mut slabs, &mut base, CHECKPOINT);
    let vacancy = base.run(|| slabs.vacancy(&sizes));
    let kv = Vacancy {
        cells: 0,
        closing: 0,
        span: 1,
        slots: 49 + 89 + 39,
    };
    let checkpoint = Vacancy { slots: 0, ..kv };
    assert_eq!(vacancy, [kv, checkpoint, Vacancy::default()]);
    assert_eq!(fit(&mut slabs, &mut base, CHECKPOINT), room);

    // The compaction for the checkpoint empties cell 1: its ten pages move to ten of the vacant
    // slots of cells 0 and 2, and the cell is closing until the moves end, its own vacant slots
    // no longer the size's.
    assert_eq!(base.run(|| slabs.migrate(&[])).len(), 10);
    let vacancy = base.run(|| slabs.vacancy(&sizes[..1]));
    assert_eq!(
        vacancy,
        [Vacancy {
            closing: 1,
            slots: 49 + 39 - 10,
            ..kv
        }]
    );
}

/// The sizes of one `room` call share the arena's cells: a free cell counted as a run of one
/// size is no run of another, and a run's worth of vacant slots a compaction fills with moved
/// pages is not also room for new pages of their size. Asked together, the KV and checkpoint
/// pages of an arena with one free cell and one cell's worth of vacant KV slots are given each
/// place once, so placing every size's stated room at once finds every page a place.
#[test]
fn the_sizes_of_one_room_call_share_the_cells() {
    let mut base = celled(4);
    let mut slabs = Slabs::new(64);
    let pages = place(&mut slabs, &mut base, KV, 3 * 99);

    // Cells 0 and 1 keep 50 and 49 of their 99 KV pages: 49 + 50 vacant slots, a run's worth;
    // cell 2 is full and cell 3 free.
    let leaving: Vec<Page> = pages
        .chunks(99)
        .zip([50, 49, 99])
        .flat_map(|(cell, kept)| cell[kept..].to_vec())
        .collect();
    base.run(|| slabs.deallocate(&leaving));

    let asked = |bytes, enough| Room {
        arena: 0,
        bytes,
        align: 256,
        enough,
    };
    let fits = base.run(|| slabs.room(&[asked(KV, 99 + 99), asked(CHECKPOINT, 8)]));
    // The KV pages take their 99 vacant slots and the free cell; the checkpoints are left the
    // cells of a compaction, which the vacant slots the KV pages took no longer hold.
    assert_eq!((fits[0].now, fits[0].after_moves), (198, 198));
    assert_eq!((fits[1].now, fits[1].after_moves), (0, 0));

    // Asked alone, each size counts the free cell and the vacant slots for itself.
    assert_eq!(fit(&mut slabs, &mut base, CHECKPOINT), (4, 8));

    // Placing every size's room of the joint answer at once finds every page a place.
    let kv: Vec<Demand> = (0..198).map(|_| demand(2, 0, KV, 64)).collect();
    assert!(base.run(|| slabs.allocate(&kv)).iter().all(Option::is_some));
}

/// A move the base did not carry out gives its destination back while its source stays: the run
/// it was emptying opens again, and its vacant slots take pages of its size.
#[test]
fn a_move_not_carried_out_opens_its_run_again() {
    let mut base = celled(3);
    let mut slabs = Slabs::new(64);
    let pages = place(&mut slabs, &mut base, KV, 3 * 99);
    let leaving: Vec<Page> = pages
        .chunks(99)
        .zip([60, 10, 99])
        .flat_map(|(cell, kept)| cell[kept..].to_vec())
        .collect();
    base.run(|| slabs.deallocate(&leaving));
    let vacant = fit(&mut slabs, &mut base, KV).0;
    assert_eq!(fit(&mut slabs, &mut base, CHECKPOINT), (0, 4));

    let moves = base.run(|| slabs.migrate(&[]));
    assert_eq!(moves.len(), 10);
    let destinations: Vec<Page> = moves
        .iter()
        .map(|planned| match &planned.to {
            Location::Page(to) => *to,
            Location::Tier(_) => panic!("a move within the arena"),
        })
        .collect();
    assert_eq!(fit(&mut slabs, &mut base, KV).0, vacant - 89 - 10);

    base.run(|| slabs.deallocate(&destinations));
    assert_eq!(fit(&mut slabs, &mut base, KV).0, vacant);
    assert_eq!(fit(&mut slabs, &mut base, CHECKPOINT), (0, 4));
}

/// An arena of four cells of KV pages, of which cells 0 to 3 keep 50, 10, 60 and 99 of their 99
/// pages: 49 + 89 + 39 vacant slots fill one run, so a compaction can empty one cell, and the
/// checkpoint size, which finds no free cell, is short of it. Returns every page placed, by
/// cell, the ones given back included.
fn kv_cells(slabs: &mut Slabs, base: &mut Base) -> Vec<Page> {
    let pages = place(slabs, base, KV, 4 * 99);
    let leaving: Vec<Page> = pages
        .chunks(99)
        .zip([50, 10, 60, 99])
        .flat_map(|(cell, kept)| cell[kept..].to_vec())
        .collect();
    base.run(|| slabs.deallocate(&leaving));

    pages
}

/// The sources of `moves`, each a move within the arena whose destination lies outside the cell
/// `emptied` it empties.
fn sources(moves: &[hlse::allocator::Move], emptied: u64) -> Vec<Page> {
    moves
        .iter()
        .map(|planned| {
            let Location::Page(to) = &planned.to else {
                panic!("a move within the arena");
            };
            assert_ne!(to.offset / CELL, emptied, "a destination outside the cell");
            planned.page
        })
        .collect()
}

/// The base refuses to move a fixed page, so no move the allocator chooses names one: a
/// compaction for a size short of room passes over the emptiest run, cell 1, while it holds a
/// fixed page, and empties cell 0, the next emptiest, which the room it counted still holds; a
/// shortage's migration empties no window that holds the fixed page either.
#[test]
fn no_move_is_chosen_of_a_run_that_holds_a_fixed_page() {
    let mut base = celled(4);
    let mut slabs = Slabs::new(64);
    let pages = kv_cells(&mut slabs, &mut base);
    base.run(|| slabs.fix(&[pages[99]], true));

    assert_eq!(fit(&mut slabs, &mut base, CHECKPOINT), (0, 4));
    let moves = base.run(|| slabs.migrate(&[]));
    assert_eq!(sources(&moves, 0), pages[..50]);

    // The same arena, short of a checkpoint page now.
    let mut base = celled(4);
    let mut slabs = Slabs::new(64);
    let pages = kv_cells(&mut slabs, &mut base);
    base.run(|| slabs.fix(&[pages[99]], true));

    let moves = base.run(|| slabs.migrate(&[demand(2, 1, CHECKPOINT, 64)]));
    assert_eq!(sources(&moves, 0), pages[..50]);
}

/// While every run that a compaction could empty holds a fixed page, `room` counts no room a
/// compaction makes, and the next `migrate` with nothing unplaced moves nothing. Once the base
/// states a page movable again, its run counts as room again and the compaction empties it.
#[test]
fn a_fixed_page_counts_no_room_until_it_is_movable_again() {
    let mut base = celled(4);
    let mut slabs = Slabs::new(64);
    let pages = kv_cells(&mut slabs, &mut base);
    let one_in_each = [pages[0], pages[99], pages[2 * 99], pages[3 * 99]];
    base.run(|| slabs.fix(&one_in_each, true));

    assert_eq!(fit(&mut slabs, &mut base, CHECKPOINT), (0, 0));
    assert!(base.run(|| slabs.migrate(&[])).is_empty());

    base.run(|| slabs.fix(&[pages[99]], false));
    assert_eq!(fit(&mut slabs, &mut base, CHECKPOINT), (0, 4));
    let moves = base.run(|| slabs.migrate(&[]));
    assert_eq!(sources(&moves, 1), pages[99..109]);
}

/// A fixed page the base gives up is fixed no longer: once cell 1's two fixed pages left, its
/// run is a compaction's again, the emptiest, and the allocator counts and empties it as it
/// does in the same arena whose pages were never fixed.
#[test]
fn a_fixed_page_given_up_leaves_its_run_movable() {
    let mut base = celled(4);
    let mut slabs = Slabs::new(64);
    let pages = kv_cells(&mut slabs, &mut base);
    base.run(|| slabs.fix(&pages[99..101], true));

    let mut unfixed_base = celled(4);
    let mut unfixed = Slabs::new(64);
    assert_eq!(kv_cells(&mut unfixed, &mut unfixed_base), pages);

    base.run(|| slabs.deallocate(&pages[99..101]));
    unfixed_base.run(|| unfixed.deallocate(&pages[99..101]));
    // The checkpoint size last: the sizes of the last `room` are those the next `migrate`
    // compacts for.
    for bytes in [KV, CHECKPOINT] {
        assert_eq!(
            fit(&mut slabs, &mut base, bytes),
            fit(&mut unfixed, &mut unfixed_base, bytes)
        );
    }
    let moves = base.run(|| slabs.migrate(&[]));
    assert_eq!(sources(&moves, 1), pages[101..109]);
}

/// The sizes of one `room` call count each run a compaction may empty once: of the four KV
/// runs, whose vacant slots fill two runs, three hold a fixed page, so one run can be emptied.
/// The checkpoint size, asked first, is given it; the convolution size asked with it is given
/// none, though asked alone it is given that run.
#[test]
fn the_sizes_of_one_room_call_count_each_movable_run_once() {
    let mut base = celled(4);
    let mut slabs = Slabs::new(64);
    let pages = place(&mut slabs, &mut base, KV, 4 * 99);
    let leaving: Vec<Page> = pages
        .chunks(99)
        .zip([10, 10, 10, 99])
        .flat_map(|(cell, kept)| cell[kept..].to_vec())
        .collect();
    base.run(|| slabs.deallocate(&leaving));
    base.run(|| slabs.fix(&[pages[0], pages[99], pages[2 * 99]], true));

    let asked = |bytes, enough| Room {
        arena: 0,
        bytes,
        align: 256,
        enough,
    };
    let fits = base.run(|| slabs.room(&[asked(CHECKPOINT, 4), asked(CONV, 992)]));
    assert_eq!((fits[0].now, fits[0].after_moves), (0, 4));
    assert_eq!((fits[1].now, fits[1].after_moves), (0, 0));

    assert_eq!(fit(&mut slabs, &mut base, CONV), (0, 992));
}

/// Taking over an arena holding pages whose bytes are not divisible by their alignment rebuilds
/// their runs at the aligned slot size in class `(slot, bytes)`, preserving every vacant slot
/// and never pinning cells whose held pages lie on the aligned grid. Exercises Qwen3.6's
/// 16,097,280-byte gated delta state page aligned to 512 KiB (slot 16,252,928, four per 62 MiB
/// cell), including cells where slot 0 is vacant and only later slots are held.
#[test]
fn takeover_rebuilds_runs_at_aligned_slot_size_for_wide_pages() {
    const STATE_ALIGN: u64 = 512 * KIB;
    const SLOT: u64 = 16_252_928;
    let pages = vec![(KV, 128 * KIB), (CONV, 64 * KIB), (CHECKPOINT, STATE_ALIGN)];
    let arena = |cells: u64| Arena {
        index: 0,
        medium: Medium::Device,
        bytes: cells * CELL,
        pages: pages.clone(),
        granularity: SLAB,
        fenced: Vec::new(),
    };
    let state_demand = |request| Demand {
        align: STATE_ALIGN,
        ..demand(request, 2, CHECKPOINT, 64)
    };
    let state_room = Room {
        arena: 0,
        bytes: CHECKPOINT,
        align: STATE_ALIGN,
        enough: 10,
    };

    // First instance fills cell 0 (4 slots) and half of cell 1 (2 slots), then leaves non-zero
    // slots occupied: cell 0 keeps slots 1 and 3, cell 1 keeps slot 1.
    let mut first_base = Base::default();
    first_base.arena(arena(2));
    let mut first = Slabs::new(64);
    let demands: Vec<Demand> = (1..=6).map(state_demand).collect();
    let placed: Vec<Page> = first_base
        .run(|| first.allocate(&demands))
        .into_iter()
        .map(|offset| Page {
            arena: 0,
            offset: offset.expect("wide page fits"),
            bytes: CHECKPOINT,
        })
        .collect();
    assert_eq!(placed[1].offset, SLOT);
    assert_eq!(placed[3].offset, 3 * SLOT);
    assert_eq!(placed[5].offset, CELL + SLOT);

    first_base.run(|| first.deallocate(&[placed[0], placed[2], placed[4]]));
    let expected_room = first_base.run(|| first.room(&[state_room]));
    let expected_vacancy = first_base.run(|| first.vacancy(&[(0, CHECKPOINT, STATE_ALIGN)]));
    assert_eq!(
        expected_room,
        [hlse::allocator::Fit {
            now: 5,
            after_moves: 5,
        }]
    );
    assert_eq!(
        expected_vacancy,
        [Vacancy {
            cells: 0,
            closing: 0,
            span: 1,
            slots: 5,
        }]
    );

    // Second instance takes over with the three held pages (all at non-zero slots) and fixes them.
    let held = [placed[1], placed[3], placed[5]];
    let mut second_base = Base::default();
    second_base.arena(arena(2));
    for page in held {
        second_base.hold(page);
    }
    let mut second = Slabs::new(64);
    second_base.run(|| second.fix(&held, true));

    assert_eq!(
        second_base.run(|| second.room(&[state_room])),
        expected_room,
        "room after takeover matches predecessor"
    );
    assert_eq!(
        second_base.run(|| second.vacancy(&[(0, CHECKPOINT, STATE_ALIGN)])),
        expected_vacancy,
        "vacancy after takeover matches predecessor"
    );

    // Five new wide pages fill every vacant slot at 512 KiB alignment without colliding with held
    // pages; a sixth finds no room.
    let more: Vec<Demand> = (10..16).map(state_demand).collect();
    let placed_after = second_base.run(|| second.allocate(&more));
    let offsets: Vec<u64> = placed_after[..5]
        .iter()
        .map(|offset| offset.expect("vacant slot found"))
        .collect();
    assert_eq!(placed_after[5], None);
    for &offset in &offsets {
        assert_eq!(offset % STATE_ALIGN, 0);
        assert!(
            held.iter()
                .all(|page| offset + CHECKPOINT <= page.offset || offset >= page.end()),
            "placed page at {offset} does not overlap held pages"
        );
    }

    // Releasing the three held pages returns their slots to the same class.
    second_base.run(|| second.deallocate(&held));
    assert_eq!(
        second_base.run(|| second.vacancy(&[(0, CHECKPOINT, STATE_ALIGN)])),
        [Vacancy {
            cells: 0,
            closing: 0,
            span: 1,
            slots: 3,
        }]
    );
    let refilled = second_base
        .run(|| second.allocate(&[state_demand(20), state_demand(21), state_demand(22)]));
    assert!(refilled.iter().all(Option::is_some));
}

/// When an arena declares two alignments with different slot sizes for the same byte length,
/// taking over a run whose first held page sits at slot 0 (matching both grids) and whose second
/// sits at slot 1 of the wider grid rebuilds the run under the wider grid rather than pinning it.
#[test]
fn takeover_disambiguates_multiple_alignments_for_the_same_page_bytes() {
    const BYTES: u64 = 512 * KIB - 256;
    const TIGHT: u64 = 256;
    const WIDE: u64 = 256 * KIB;
    const WIDE_SLOT: u64 = 512 * KIB;

    let arena = Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 2 * SLAB,
        // Include a 2 MiB page class alongside the two alignments of `BYTES` so each cell is
        // 2 MiB (4 wide slots) and both held pages lie inside cell 0.
        pages: vec![(BYTES, TIGHT), (BYTES, WIDE), (SLAB, TIGHT)],
        granularity: SLAB,
        fenced: Vec::new(),
    };
    let wide_demand = |request| Demand {
        align: WIDE,
        ..demand(request, 0, BYTES, 64)
    };

    let mut first_base = Base::default();
    first_base.arena(arena.clone());
    let mut first = Slabs::new(64);
    let placed = first_base.run(|| first.allocate(&[wide_demand(1), wide_demand(2)]));
    assert_eq!(placed, [Some(0), Some(WIDE_SLOT)]);

    let mut second_base = Base::default();
    second_base.arena(arena);
    for offset in placed.into_iter().flatten() {
        second_base.hold(Page {
            arena: 0,
            offset,
            bytes: BYTES,
        });
    }
    let mut second = Slabs::new(64);
    let room = second_base.run(|| {
        second.room(&[Room {
            arena: 0,
            bytes: BYTES,
            align: WIDE,
            enough: 10,
        }])
    });
    assert_eq!(
        room,
        [hlse::allocator::Fit {
            now: 6,
            after_moves: 6,
        }]
    );
    assert_eq!(
        second_base.run(|| second.vacancy(&[(0, BYTES, WIDE)])),
        [Vacancy {
            cells: 1,
            closing: 0,
            span: 1,
            slots: 2,
        }]
    );
    let next = second_base.run(|| second.allocate(&[wide_demand(3), wide_demand(4)]));
    assert_eq!(next, [Some(2 * WIDE_SLOT), Some(3 * WIDE_SLOT)]);
}

/// Lowering an arena's bound (`arena.bytes`) below live pages causes periodic `migrate(&[])` to
/// evacuate movable pages extending past `limit_bytes` strictly below `end`, skipping fixed pages
/// and pages inside a straddling cell that already lie within `limit_bytes`.
#[test]
fn evacuate_tail_moves_pages_past_shrunk_bound_below_end() {
    let pages = vec![(KV, 128 * KIB), (CONV, 64 * KIB), (CHECKPOINT, 512 * KIB)];
    let mut base = Base::default();
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 4 * CELL,
        pages: pages.clone(),
        granularity: SLAB,
        fenced: Vec::new(),
    });
    let mut slabs = Slabs::new(64);

    // Fill 4 cells of CHECKPOINT (4 pages per 62 MiB cell = 16 pages total), then free cell 0
    // so room exists below the shrunk bound.
    let state_demand = |request| Demand {
        align: 512 * KIB,
        ..demand(request, 2, CHECKPOINT, 64)
    };
    let placed: Vec<Page> = base
        .run(|| slabs.allocate(&(1..=16).map(state_demand).collect::<Vec<_>>()))
        .into_iter()
        .map(|offset| Page {
            arena: 0,
            offset: offset.expect("fits in 4 cells"),
            bytes: CHECKPOINT,
        })
        .collect();
    base.run(|| slabs.deallocate(&placed[0..4]));

    // Fix one page in cell 3 (placed[14]) to verify fixed pages are left untouched.
    base.run(|| slabs.fix(&[placed[14]], true));

    // Shrink the bound into the middle of cell 2: first 2 slots of cell 2 lie `<= limit_bytes`,
    // last 2 slots of cell 2 and all of cell 3 lie `> limit_bytes`.
    let limit_bytes = 2 * CELL + 2 * 16_252_928;
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: limit_bytes,
        pages,
        granularity: SLAB,
        fenced: Vec::new(),
    });

    // Periodic empty `migrate(&[])` evacuates movable pages past `limit_bytes` (highest cells
    // first, within the configured copy budget) into cell 0 (`< limit_bytes`).
    let mut all_moves = Vec::new();
    for _ in 0..4 {
        let moves = base.run(|| slabs.migrate(&[]));
        if moves.is_empty() {
            break;
        }
        for mv in &moves {
            assert!(
                mv.page.end() > limit_bytes,
                "only pages extending past limit_bytes may be evacuated: {mv:?}"
            );
            assert_ne!(mv.page, placed[14], "fixed page must not be evacuated");
            let Location::Page(dst) = mv.to else {
                panic!("expected in-arena destination, got {:?}", mv.to);
            };
            assert!(
                dst.end() <= limit_bytes,
                "destination must lie strictly within limit_bytes: {dst:?} > {limit_bytes}"
            );
        }
        let freed: Vec<Page> = moves.iter().map(|mv| mv.page).collect();
        all_moves.extend(moves);
        base.run(|| slabs.deallocate(&freed));
    }

    // Cell 3 had 3 movable pages (placed[12], [13], [15]); cell 2 had 2 pages past `limit_bytes`
    // (placed[10], [11]); cell 0 held 4 vacant slots, so 4 movable tail pages relocated into cell 0
    // (and neither fixed placed[14] nor below-limit placed[8..10] moved).
    assert_eq!(all_moves.len(), 4);
    assert!(
        all_moves
            .iter()
            .all(|mv| mv.page != placed[8] && mv.page != placed[9])
    );
}

/// Tail-evacuation moves out of runs past a shrunk bound (`head + span > end`) must not inflate
/// `Mirror::closing` (`vacancy().closing` / `room().after_moves`), and resizing back across an
/// in-flight closing run keeps `closing` exact through completion.
#[test]
fn evacuate_tail_past_bound_does_not_inflate_closing_room() {
    let pages = vec![(KV, 128 * KIB), (CONV, 64 * KIB), (CHECKPOINT, 512 * KIB)];
    let mut base = Base::default();
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 3 * CELL,
        pages: pages.clone(),
        granularity: SLAB,
        fenced: Vec::new(),
    });
    let mut slabs = Slabs::new(64);

    let state_demand = |request| Demand {
        align: 512 * KIB,
        ..demand(request, 2, CHECKPOINT, 64)
    };
    let placed: Vec<Page> = base
        .run(|| slabs.allocate(&(1..=12).map(state_demand).collect::<Vec<_>>()))
        .into_iter()
        .map(|offset| Page {
            arena: 0,
            offset: offset.expect("fits in 3 cells"),
            bytes: CHECKPOINT,
        })
        .collect();
    // Free cell 0 so cell 2's tail pages can evacuate into cell 0; cell 1 stays full.
    base.run(|| slabs.deallocate(&placed[0..4]));

    // Lower bound to 2 cells: cell 2 lies past `end`.
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 2 * CELL,
        pages: pages.clone(),
        granularity: SLAB,
        fenced: Vec::new(),
    });
    let moves = base.run(|| slabs.migrate(&[]));
    assert_eq!(moves.len(), 4);

    // While cell 2 is closing past `end`, `closing` within `0..end` must stay 0 so `room()`
    // reports no phantom capacity for another page size (`KV`).
    let vac = base.run(|| slabs.vacancy(&[(0, KV, 128 * KIB)]));
    assert_eq!(vac[0].closing, 0);
    let fits = base.run(|| {
        slabs.room(&[Room {
            arena: 0,
            bytes: KV,
            align: 128 * KIB,
            enough: 8,
        }])
    });
    assert_eq!(fits[0].now, 0);
    assert_eq!(fits[0].after_moves, 0);

    // Growing back to 3 cells brings the still-closing cell 2 inside `0..end` on the next
    // mirror sync (`room`), so `closing` becomes 1, then returns cleanly to 0 when the evacuated
    // sources are deallocated.
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 3 * CELL,
        pages,
        granularity: SLAB,
        fenced: Vec::new(),
    });
    let fits_grown = base.run(|| {
        slabs.room(&[Room {
            arena: 0,
            bytes: KV,
            align: 128 * KIB,
            enough: 8,
        }])
    });
    assert!(fits_grown[0].after_moves > fits_grown[0].now);
    let vac_grown = base.run(|| slabs.vacancy(&[(0, KV, 128 * KIB)]));
    assert_eq!(vac_grown[0].closing, 1);

    let freed: Vec<Page> = moves.iter().map(|mv| mv.page).collect();
    base.run(|| slabs.deallocate(&freed));
    let vac_done = base.run(|| slabs.vacancy(&[(0, KV, 128 * KIB)]));
    assert_eq!(vac_done[0].closing, 0);
}

/// When a tail cell past a lowered bound holds a large page class (`CHECKPOINT`) whose own class
/// has zero vacant slots and zero free cells below `end`, `evacuate_tail` must compact
/// partially-vacant runs of other classes below `end` to free a whole cell so the next step
/// evacuates the tail class without deadlocking.
#[test]
fn evacuate_tail_breaks_cross_class_deadlock_by_compacting_below_bound() {
    let pages = vec![(KV, 128 * KIB), (CONV, 64 * KIB), (CHECKPOINT, 512 * KIB)];
    let mut base = Base::default();
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 3 * CELL,
        pages: pages.clone(),
        granularity: SLAB,
        fenced: Vec::new(),
    });
    let mut slabs = Slabs::new(64);

    // Fill cells 0 and 1 with KV (99 slots/cell = 198 pages) and cell 2 with CHECKPOINT (4 pages).
    let kv_demand = |request| Demand {
        align: 128 * KIB,
        ..demand(request, 0, KV, 64)
    };
    let state_demand = |request| Demand {
        align: 512 * KIB,
        ..demand(request, 2, CHECKPOINT, 64)
    };
    let kv_placed: Vec<Page> = base
        .run(|| slabs.allocate(&(1..=198).map(kv_demand).collect::<Vec<_>>()))
        .into_iter()
        .map(|offset| Page {
            arena: 0,
            offset: offset.expect("KV fits in cells 0..2"),
            bytes: KV,
        })
        .collect();
    let state_placed: Vec<Page> = base
        .run(|| slabs.allocate(&(200..=203).map(state_demand).collect::<Vec<_>>()))
        .into_iter()
        .map(|offset| Page {
            arena: 0,
            offset: offset.expect("CHECKPOINT fits in cell 2"),
            bytes: CHECKPOINT,
        })
        .collect();

    // Free half of cell 0 and half of cell 1 (50 slots each -> 100 vacant KV slots across 2 runs,
    // zero free whole cells, zero CHECKPOINT slots below `2 * CELL`).
    base.run(|| slabs.deallocate(&kv_placed[0..50]));
    base.run(|| slabs.deallocate(&kv_placed[99..149]));

    // Lower bound to `2 * CELL`: cell 2's CHECKPOINT pages lie strictly past `end`.
    let limit_bytes = 2 * CELL;
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: limit_bytes,
        pages,
        granularity: SLAB,
        fenced: Vec::new(),
    });

    // Step 1: CHECKPOINT cannot place directly (`avail == 0`), so `evacuate_tail` triggers
    // below-bound compaction of one half-empty KV cell into the other to free a 62 MiB cell.
    let wave1 = base.run(|| slabs.migrate(&[]));
    assert_eq!(
        wave1.len(),
        49,
        "must compact the 49 remaining KV pages out of one cell below bound"
    );
    assert!(
        wave1.iter().all(|mv| mv.page.bytes == KV),
        "wave 1 compacts KV below bound to free a whole cell: {wave1:?}"
    );
    let freed1: Vec<Page> = wave1.iter().map(|mv| mv.page).collect();
    base.run(|| slabs.deallocate(&freed1));

    // Step 2: the newly freed whole cell below `2 * CELL` immediately receives all 4 tail
    // CHECKPOINT pages from cell 2.
    let wave2 = base.run(|| slabs.migrate(&[]));
    assert_eq!(wave2.len(), 4);
    for mv in &wave2 {
        assert_eq!(mv.page.bytes, CHECKPOINT);
        assert!(mv.page.end() > limit_bytes);
        assert!(state_placed.contains(&mv.page));
        let Location::Page(dst) = mv.to else {
            panic!("expected in-arena destination, got {:?}", mv.to);
        };
        assert!(dst.end() <= limit_bytes);
    }
}

/// A tail run past a lowered bound whose first partial evacuation wave is still in flight
/// (`closing > 0`) must continue streaming remaining un-moving slots on subsequent `migrate(&[])`
/// calls as room frees below `end`, without double-moving any in-flight slot.
#[test]
fn evacuate_tail_streams_partial_waves_out_of_closing_tail_cell() {
    let pages = vec![(KV, 128 * KIB), (CONV, 64 * KIB), (CHECKPOINT, 512 * KIB)];
    let mut base = Base::default();
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 2 * CELL,
        pages: pages.clone(),
        granularity: SLAB,
        fenced: Vec::new(),
    });
    let mut slabs = Slabs::new(64);

    let kv_demand = |request| Demand {
        align: 128 * KIB,
        ..demand(request, 0, KV, 64)
    };
    let placed: Vec<Page> = base
        .run(|| slabs.allocate(&(1..=129).map(kv_demand).collect::<Vec<_>>()))
        .into_iter()
        .map(|offset| Page {
            arena: 0,
            offset: offset.expect("fits in 2 cells"),
            bytes: KV,
        })
        .collect();
    // Free 10 slots in cell 0 so only 10 of cell 1's 30 pages fit in wave 1.
    base.run(|| slabs.deallocate(&placed[0..10]));

    let limit_bytes = CELL;
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: limit_bytes,
        pages,
        granularity: SLAB,
        fenced: Vec::new(),
    });

    let wave1 = base.run(|| slabs.migrate(&[]));
    assert_eq!(wave1.len(), 10);
    // Without retiring wave 1 yet (cell 1 remains closing), free 10 more slots in cell 0.
    base.run(|| slabs.deallocate(&placed[10..20]));

    let wave2 = base.run(|| slabs.migrate(&[]));
    assert_eq!(
        wave2.len(),
        10,
        "closing tail cell must keep streaming remaining un-moving slots"
    );
    for mv2 in &wave2 {
        assert!(mv2.page.end() > limit_bytes);
        assert!(
            wave1.iter().all(|mv1| mv1.page != mv2.page),
            "in-flight slot must never be moved twice: {:?}",
            mv2.page
        );
    }
}

/// Multi-cell tail evacuation drains all tail cells fitting within the caller's `copy_budget`.
#[test]
fn evacuate_tail_drains_multiple_cells_within_byte_budget() {
    let pages = vec![(KV, 128 * KIB), (CONV, 64 * KIB), (CHECKPOINT, 512 * KIB)];
    let mut base = Base::default();
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 8 * CELL,
        pages: pages.clone(),
        granularity: SLAB,
        fenced: Vec::new(),
    });
    let mut slabs = Slabs::with_copy_budget(64, 512 * MIB);

    let state_demand = |request| Demand {
        align: 512 * KIB,
        ..demand(request, 2, CHECKPOINT, 64)
    };
    let placed: Vec<Page> = base
        .run(|| slabs.allocate(&(1..=32).map(state_demand).collect::<Vec<_>>()))
        .into_iter()
        .map(|offset| Page {
            arena: 0,
            offset: offset.expect("fits in 8 cells"),
            bytes: CHECKPOINT,
        })
        .collect();
    // Free cells 0..4 (16 slots), leaving cells 4..8 (16 pages = ~256 MiB <= 512 MiB copy_budget).
    base.run(|| slabs.deallocate(&placed[0..16]));

    let limit_bytes = 4 * CELL;
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: limit_bytes,
        pages,
        granularity: SLAB,
        fenced: Vec::new(),
    });

    let moves = base.run(|| slabs.migrate(&[]));
    assert_eq!(
        moves.len(),
        16,
        "all 4 tail cells (~256 MiB) must evacuate in one migrate call within copy_budget"
    );
    assert!(moves.iter().all(|mv| mv.page.end() > limit_bytes));
}

/// Tail evacuation in native mode must strictly respect `set_arena_mapped`: pages in
/// `(limit_bytes, mapped]` are evacuated below `limit_bytes`, while unmapped tail pages strictly
/// past `mapped` (`page.end() > mapped`) are never chosen as move sources.
#[test]
fn evacuate_tail_native_respects_mapped_ceiling() {
    let pages = vec![(KV, 128 * KIB), (CONV, 64 * KIB), (CHECKPOINT, 512 * KIB)];
    let arena = Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 4 * CELL,
        pages,
        granularity: SLAB,
        fenced: Vec::new(),
    };
    let mut slabs = Slabs::new_native(64, 0, vec![arena]);

    let state_demand = |request| Demand {
        align: 512 * KIB,
        ..demand(request, 2, CHECKPOINT, 64)
    };
    let demands: Vec<Demand> = (1..=16).map(state_demand).collect();
    let placed: Vec<Page> = slabs
        .allocate_native(&demands, |_| 1)
        .into_iter()
        .map(|offset| Page {
            arena: 0,
            offset: offset.expect("fits in 4 cells"),
            bytes: CHECKPOINT,
        })
        .collect();
    // Free cell 0 (4 slots) to receive evacuated tail pages.
    slabs.deallocate_native(&placed[0..4]);

    // Bound at 2 * CELL, mapped ceiling at 3 * CELL: cell 2 is in `(bound, mapped]` (4 pages),
    // while cell 3 lies strictly above `mapped` (4 pages) and must NOT be evacuated.
    let bound = 2 * CELL;
    let mapped = 3 * CELL;
    slabs.set_arena_quota(0, bound);

    let moves = slabs.migrate_native(&[], 0, &std::collections::BTreeMap::from([(0, mapped)]));
    assert_eq!(
        moves.len(),
        4,
        "only the 4 pages in (bound, mapped] should evacuate: {moves:?}"
    );
    for mv in &moves {
        assert!(
            mv.page.end() > bound && mv.page.end() <= mapped,
            "moved page must lie strictly within (bound, mapped]: {:?} (bound={bound}, mapped={mapped})",
            mv.page
        );
    }

    // When `mapped <= bound`, zero tail pages lie in `(bound, mapped]` even with pages past `bound`.
    slabs.deallocate_native(&moves.iter().map(|mv| mv.page).collect::<Vec<_>>());
    assert!(
        slabs
            .migrate_native(&[], 0, &std::collections::BTreeMap::from([(0, bound)]))
            .is_empty(),
        "no pages may evacuate once mapped <= bound"
    );
}

/// Cell sizing honors each arena's host-reported [`Arena::granularity`] rather than assuming a
/// fixed 2 MiB slab, and falls back cleanly when `granularity == 0`.
#[test]
fn slabs_honors_dynamic_arena_granularity_and_zero_fallback() {
    // 4 MiB device granularity: two demands of distinct sizes land at 0 and 4 MiB.
    let mut base = Base::default();
    let gran_4m = 4 * MIB;
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 3 * gran_4m,
        pages: Vec::new(),
        granularity: gran_4m,
        fenced: Vec::new(),
    });
    let mut slabs = Slabs::new(64);
    let placed =
        base.run(|| slabs.allocate(&[demand(1, 0, 256 * KIB, 64), demand(1, 1, 512 * KIB, 64)]));
    assert_eq!(placed, vec![Some(0), Some(gran_4m)]);

    // 64 KiB host granularity: two demands of distinct sizes land at 0 and 64 KiB.
    let mut host_base = Base::default();
    let gran_64k = 64 * KIB;
    host_base.arena(Arena {
        index: 0,
        medium: Medium::Host,
        bytes: 4 * gran_64k,
        pages: Vec::new(),
        granularity: gran_64k,
        fenced: Vec::new(),
    });
    let mut host_slabs = Slabs::new(64);
    let host_placed = host_base
        .run(|| host_slabs.allocate(&[demand(1, 0, 16 * KIB, 64), demand(1, 1, 32 * KIB, 64)]));
    assert_eq!(host_placed, vec![Some(0), Some(gran_64k)]);

    // `granularity == 0` with declared pages derives the slab quantum from the largest declared
    // aligned page size without dividing by zero.
    let mut unspec = Base::default();
    unspec.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 4 * MIB,
        pages: vec![(256 * KIB, 256), (MIB, 256)],
        granularity: 0,
        fenced: Vec::new(),
    });
    let mut unspec_slabs = Slabs::new(64);
    let unspec_placed =
        unspec.run(|| unspec_slabs.allocate(&[demand(1, 0, 256 * KIB, 64), demand(1, 1, MIB, 64)]));
    assert_eq!(unspec_placed, vec![Some(0), Some(MIB)]);

    // `granularity == 0` with no declared pages works for both zero-sized and non-zero arenas.
    let mut empty_unspec = Base::default();
    empty_unspec.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 0,
        pages: Vec::new(),
        granularity: 0,
        fenced: Vec::new(),
    });
    let mut empty_slabs = Slabs::new(64);
    assert_eq!(
        empty_unspec.run(|| empty_slabs.allocate(&[demand(1, 0, 256 * KIB, 64)])),
        vec![None]
    );

    let mut nodata = Base::default();
    nodata.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 4 * MIB,
        pages: Vec::new(),
        granularity: 0,
        fenced: Vec::new(),
    });
    let mut nodata_slabs = Slabs::new(64);
    assert_eq!(
        nodata.run(|| nodata_slabs.allocate(&[demand(1, 0, 256 * KIB, 64)])),
        vec![Some(0)]
    );
}

/// `cell_of` and `span_of` stay overflow-free and `O(1)` across extreme granularities: huge
/// (`1 << 60`, `u64::MAX`), non-power-of-two (`3 MiB`, `100_000`), and tiny (`1`, `64`) bytes.
#[test]
fn cell_of_and_span_of_handle_extreme_and_non_power_of_two_granularities() {
    use super::index::{cell_of, span_of};

    // Huge granularities must never overflow `u64`, wrap `cell_of` to `0`, or inflate logical
    // cells above declared page scale.
    let huge = 1u64 << 60;
    assert_eq!(cell_of(&[(3 * MIB, 256)], huge, huge), 3 * MIB);
    assert_eq!(cell_of(&[], huge, huge), huge);
    assert_eq!(cell_of(&[(huge, 256)], huge, huge), huge);
    assert_eq!(span_of(3 * MIB, huge), 1);

    assert_eq!(cell_of(&[(3 * MIB, 256)], u64::MAX, u64::MAX), 3 * MIB);
    assert_eq!(cell_of(&[], u64::MAX, u64::MAX), u64::MAX);
    assert_eq!(cell_of(&[(u64::MAX, 1)], u64::MAX, u64::MAX), u64::MAX);
    assert!(cell_of(&[(u64::MAX - 3, 16)], 0, u64::MAX) > 0);
    assert_eq!(span_of(3 * MIB, u64::MAX), 1);
    assert_eq!(span_of(u64::MAX, u64::MAX), 1);

    // End-to-end allocation with huge granularity (`1 << 60`): with no declared pages the cell is
    // `huge` (1 cell in a `huge`-byte arena, no divide-by-zero); with declared `3 MiB` pages in a
    // `12 MiB` arena the cell stays `3 MiB` rather than inflating to `huge` (0 cells).
    let mut huge_undeclared_base = Base::default();
    huge_undeclared_base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: huge,
        pages: Vec::new(),
        granularity: huge,
        fenced: Vec::new(),
    });
    let mut huge_undeclared_slabs = Slabs::new(64);
    assert_eq!(
        huge_undeclared_base.run(|| huge_undeclared_slabs.allocate(&[demand(1, 0, 3 * MIB, 64)])),
        vec![Some(0)]
    );

    let mut huge_declared_base = Base::default();
    huge_declared_base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 12 * MIB,
        pages: vec![(3 * MIB, 256)],
        granularity: huge,
        fenced: Vec::new(),
    });
    let mut huge_declared_slabs = Slabs::new(64);
    assert_eq!(
        huge_declared_base.run(|| {
            huge_declared_slabs.allocate(&[demand(1, 0, 3 * MIB, 64), demand(1, 1, 3 * MIB, 64)])
        }),
        vec![Some(0), Some(3 * MIB)]
    );

    // Non-power-of-two granularities (`3 MiB` and `100_000` bytes).
    let gran_3m = 3 * MIB;
    assert_eq!(
        cell_of(&[(MIB, 256), (gran_3m, 256)], gran_3m, 6 * MIB),
        gran_3m
    );
    let cell_100k = cell_of(&[(50_000, 1), (100_000, 1)], 100_000, 1_000_000);
    assert_eq!(cell_100k, 100_000);

    let mut non_pow2 = Base::default();
    non_pow2.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 4 * 100_000,
        pages: vec![(50_000, 1), (100_000, 1)],
        granularity: 100_000,
        fenced: Vec::new(),
    });
    let mut non_pow2_slabs = Slabs::new(64);
    let non_pow2_placed = non_pow2.run(|| {
        non_pow2_slabs.allocate(&[
            Demand {
                align: 1,
                ..demand(1, 0, 50_000, 64)
            },
            Demand {
                align: 1,
                ..demand(1, 1, 100_000, 64)
            },
        ])
    });
    assert_eq!(non_pow2_placed, vec![Some(0), Some(100_000)]);

    // Tiny granularities (`1` and `64` bytes) with multi-MiB pages must finish in O(1) without
    // overflowing 32-bit `usize` on `wasm32` or scanning millions of candidates.
    assert_eq!(
        cell_of(&[(2 * MIB, 256), (3 * MIB, 256)], 64, 64 * MIB),
        6 * MIB
    );
    assert_eq!(
        cell_of(&[(2 * MIB, 256), (3 * MIB, 256)], 1, 64 * MIB),
        6 * MIB
    );
    assert_eq!(cell_of(&[(128 * MIB, 256)], 1, 256 * MIB), 128 * MIB);
    assert_eq!(
        span_of(5 * (1 << 30), 1) as u64,
        usize::try_from(5u64 * (1 << 30)).unwrap_or(usize::MAX) as u64
    );
}

/// An arena initialized empty with zero capacity and unspecified granularity (`0`) must adopt the
/// real `(pages, granularity)` when the host later grows it, while an explicit `granularity == 1`
/// must never be confused with the unspecified placeholder.
#[test]
fn empty_arena_adopts_late_granularity_and_preserves_explicit_one_byte_granularity() {
    // Case 1: start empty with `granularity == 0`, then grow with `granularity == 2 MiB`.
    let mut base = Base::default();
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 0,
        pages: Vec::new(),
        granularity: 0,
        fenced: Vec::new(),
    });
    let mut slabs = Slabs::new(64);
    assert_eq!(
        base.run(|| slabs.allocate(&[demand(1, 0, 256 * KIB, 64)])),
        vec![None]
    );

    // Grow to 8 MiB with declared pages and a coarser 2 MiB granularity: unit must settle to the
    // page-sized 512 KiB cell (NOT collapse into an 8 MiB cell or inflate to 2 MiB), so two
    // distinct page sizes land at `0` and `512 KiB`.
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 8 * MIB,
        pages: vec![(256 * KIB, 256), (512 * KIB, 256)],
        granularity: 2 * MIB,
        fenced: Vec::new(),
    });
    let placed =
        base.run(|| slabs.allocate(&[demand(1, 0, 256 * KIB, 64), demand(1, 1, 512 * KIB, 64)]));
    assert_eq!(placed, vec![Some(0), Some(512 * KIB)]);

    // Case 1b: empty arena with `granularity == 0` growing with `pages: []` and `granularity == 2 MiB`
    // adopts the host granularity (2 MiB) rather than collapsing into one 8 MiB cell.
    let mut undeclared_base = Base::default();
    undeclared_base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 0,
        pages: Vec::new(),
        granularity: 0,
        fenced: Vec::new(),
    });
    let mut undeclared_slabs = Slabs::new(64);
    assert_eq!(
        undeclared_base.run(|| undeclared_slabs.allocate(&[demand(1, 0, 256 * KIB, 64)])),
        vec![None]
    );
    undeclared_base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 8 * MIB,
        pages: Vec::new(),
        granularity: 2 * MIB,
        fenced: Vec::new(),
    });
    let undeclared_placed = undeclared_base.run(|| {
        undeclared_slabs.allocate(&[demand(1, 0, 256 * KIB, 64), demand(1, 1, 512 * KIB, 64)])
    });
    assert_eq!(undeclared_placed, vec![Some(0), Some(2 * MIB)]);

    // Case 2: start empty with explicit `granularity == 1`, then grow to 64 bytes.
    // `unit_settled` must keep `unit == 1` instead of rewriting it to 64 bytes.
    let mut byte_base = Base::default();
    byte_base.arena(Arena {
        index: 0,
        medium: Medium::Host,
        bytes: 0,
        pages: Vec::new(),
        granularity: 1,
        fenced: Vec::new(),
    });
    let mut byte_slabs = Slabs::new(64);
    let one_byte = |context| Demand {
        align: 1,
        ..demand(1, context, 1, 64)
    };
    let two_byte = |context| Demand {
        align: 1,
        ..demand(1, context, 2, 64)
    };
    assert_eq!(
        byte_base.run(|| byte_slabs.allocate(&[one_byte(0)])),
        vec![None]
    );

    byte_base.arena(Arena {
        index: 0,
        medium: Medium::Host,
        bytes: 64,
        pages: Vec::new(),
        granularity: 1,
        fenced: Vec::new(),
    });
    let byte_placed = byte_base.run(|| byte_slabs.allocate(&[one_byte(0), two_byte(1)]));
    assert_eq!(byte_placed, vec![Some(0), Some(1)]);
}

/// A coarse physical VMM slab export granularity (256 MiB) must never inflate logical cells to
/// 256 MiB / 512 MiB / 1 GiB when smaller page sizes are declared: cells stay page-sized,
/// divisible by every declared page alignment, within 1/64 waste for every declared page, and
/// avoid starving large state pages during coexistence or sub-granularity arena quotas.
#[test]
fn coarse_vmm_granularity_does_not_inflate_cells_or_starve_large_pages() {
    use super::index::cell_of;
    use crate::arena::aligned_size;

    const VMM_SLAB: u64 = 256 * MIB;
    const DP4_CONV: u64 = 256 * KIB;
    const DP4_KV: u64 = 2_621_440; // 2.5 MiB
    const DP4_STATE: u64 = 4 * CHECKPOINT; // 64_389_120 (~61.4 MiB)

    let check_invariants = |pages: &[(u64, u64)], max_cell: u64, label: &str| {
        let cell = cell_of(pages, VMM_SLAB, 16 * VMM_SLAB);
        assert!(
            cell > 0 && cell <= max_cell,
            "{label}: cell {cell} must stay page-sized (<= {max_cell}), not inflate to VMM_SLAB"
        );
        for &(bytes, align) in pages {
            let slot = aligned_size(bytes, align);
            assert!(cell >= slot, "{label}: cell {cell} < slot {slot}");
            assert!(
                cell.is_multiple_of(align.max(1)),
                "{label}: cell {cell} is not divisible by align {align}"
            );
            let waste = cell % slot;
            assert!(
                u128::from(waste) * 64 <= u128::from(cell),
                "{label}: cell {cell} wastes {waste} bytes (> 1/64) for slot {slot}"
            );
        }
        cell
    };

    // TP4 page profiles (64 KiB / 640 KiB / ~16 MiB) with uniform and engine-native alignments.
    let tp4_uniform = [(CONV, 256), (KV, 256), (CHECKPOINT, 256)];
    check_invariants(&tp4_uniform, 64 * MIB, "TP4 uniform align");

    let tp4_aligned = [(CONV, 64 * KIB), (KV, 128 * KIB), (CHECKPOINT, 512 * KIB)];
    let tp4_cell = check_invariants(&tp4_aligned, 64 * MIB, "TP4 engine align");
    assert_eq!(tp4_cell, 31 * MIB);

    // DP4 page profiles (256 KiB / 2.5 MiB / ~64 MiB) with uniform and engine-native alignments.
    let dp4_uniform = [(DP4_CONV, 256), (DP4_KV, 256), (DP4_STATE, 256)];
    check_invariants(&dp4_uniform, 160 * MIB, "DP4 uniform align");

    let dp4_aligned = [
        (DP4_CONV, 256 * KIB),
        (DP4_KV, 512 * KIB),
        (DP4_STATE, 512 * KIB),
    ];
    let dp4_cell = check_invariants(&dp4_aligned, 160 * MIB, "DP4 engine align");
    assert_eq!(dp4_cell, 123 * MIB);

    // Non-power-of-two alignments must all divide the resulting cell boundary.
    let coprime = [(1000, 6), (2000, 8)];
    check_invariants(&coprime, 16 * KIB, "non-power-of-two alignments");

    // End-to-end coexistence under 256 MiB VMM granularity (1 GiB arena): placing one 64 KiB
    // conv page and one 640 KiB KV page consumes only two 31 MiB cells, leaving room for dozens
    // of 16 MiB state pages instead of pinning the entire 1 GiB arena into two 512 MiB cells.
    let mut coex_base = Base::default();
    coex_base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 4 * VMM_SLAB,
        pages: tp4_aligned.to_vec(),
        granularity: VMM_SLAB,
        fenced: Vec::new(),
    });
    let mut coex = Slabs::new(64);
    let placed = coex_base.run(|| {
        coex.allocate(&[
            Demand {
                align: 64 * KIB,
                ..demand(1, 0, CONV, 64)
            },
            Demand {
                align: 128 * KIB,
                ..demand(1, 1, KV, 64)
            },
            Demand {
                align: 512 * KIB,
                ..demand(1, 2, CHECKPOINT, 64)
            },
        ])
    });
    assert_eq!(
        placed,
        vec![Some(0), Some(tp4_cell), Some(2 * tp4_cell)],
        "conv, KV, and state pages must each open compact 31 MiB cells"
    );
    assert!(placed[2].unwrap().is_multiple_of(512 * KIB));
    let state_fit = coex_base.run(|| {
        coex.room(&[Room {
            arena: 0,
            bytes: CHECKPOINT,
            align: 512 * KIB,
            enough: 100,
        }])
    })[0];
    assert!(
        state_fit.now >= 60,
        "1 GiB arena must retain abundant 16 MiB state capacity alongside small pages: {state_fit:?}"
    );

    // Sub-granularity arena quota (144.5 MiB < 256 MiB VMM slab, reproducing live W4 switch):
    // logical cells stay usable instead of rounding down to zero cells and deadlocking.
    let mut sub_base = Base::default();
    sub_base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 151_519_232,
        pages: tp4_aligned.to_vec(),
        granularity: VMM_SLAB,
        fenced: Vec::new(),
    });
    let mut sub = Slabs::new(64);
    let sub_placed = sub_base.run(|| {
        sub.allocate(&[
            Demand {
                align: 64 * KIB,
                ..demand(1, 0, CONV, 64)
            },
            Demand {
                align: 128 * KIB,
                ..demand(1, 1, KV, 64)
            },
            Demand {
                align: 512 * KIB,
                ..demand(1, 2, CHECKPOINT, 64)
            },
        ])
    });
    assert!(
        sub_placed.iter().all(Option::is_some),
        "sub-256 MiB quota must place all three page classes cleanly: {sub_placed:?}"
    );
}

/// `Slabs::room_readonly_native` must match `Slabs::room_native` identically both on a brand-new
/// uninitialized empty arena (before any allocation materializes its `Mirror`) and after live
/// mixed-size fragmentation.
#[test]
fn room_readonly_native_matches_room_native_on_uninitialized_and_fragmented_arenas() {
    let small: u64 = 4096;
    let large: u64 = 4 * small;
    let arena = Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 2 * large,
        pages: vec![(small, small), (large, small)],
        granularity: large,
        fenced: Vec::new(),
    };
    let mut slabs = Slabs::new_native(64, u64::MAX, vec![arena]);
    let query = [
        Room {
            arena: 0,
            bytes: large,
            align: small,
            enough: u64::MAX,
        },
        Room {
            arena: 0,
            bytes: small,
            align: small,
            enough: u64::MAX,
        },
    ];

    // Before first allocation: `room_readonly_native` sees the full empty arena without lazily
    // mutating the mirror, matching `room_native` exactly.
    let readonly_empty = slabs.room_readonly_native(&query);
    let native_empty = slabs.room_native(&query);
    assert_eq!(readonly_empty, native_empty);
    assert_eq!(readonly_empty[0].now, 2);

    // Fragment both cells with one fixed small page each -> 0 large slots available despite free
    // bytes; `room_readonly_native` agrees with `room_native`.
    let placed = slabs.allocate_native(
        &[
            Demand {
                align: small,
                ..demand(1, 0, small, 0)
            },
            Demand {
                align: small,
                ..demand(1, 1, large, 0)
            },
        ],
        |_| 0,
    );
    let first = Page {
        arena: 0,
        offset: placed[0].expect("small page fits"),
        bytes: small,
    };
    let second = Page {
        arena: 0,
        offset: placed[1].expect("large page fits"),
        bytes: large,
    };
    slabs.fix_native(&[first], true);
    slabs.deallocate_native(&[second]);

    let readonly_frag = slabs.room_readonly_native(&[query[0]]);
    let native_frag = slabs.room_native(&[query[0]]);
    assert_eq!(readonly_frag, native_frag);
    assert_eq!(readonly_frag[0].after_moves, 1);
}

/// Whether an empty arena places a set of pages follows the cells its runs take: a run of four
/// checkpoints takes a cell, and a cell holds 99 KV pages, so four cells hold 16 checkpoints, or
/// 12 beside 99 KV pages, and no more. The answer reads no page the allocator placed and
/// changes nothing: a full arena answers as an empty one does, and its room is the same after.
#[test]
fn holds_answers_for_the_empty_arena_by_the_cells_its_runs_take() {
    let mut base = celled(4);
    let mut slabs = Slabs::new(64);
    let arena = Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 4 * CELL + 30 * SLAB,
        pages: vec![(KV, 256), (CONV, 256), (CHECKPOINT, 256)],
        granularity: SLAB,
        fenced: Vec::new(),
    };
    let pages = |checkpoints: u64, kv: u64| {
        [(CHECKPOINT, checkpoints), (KV, kv)].map(|(bytes, enough)| Room {
            arena: 0,
            bytes,
            align: 256,
            enough,
        })
    };
    let holds = |slabs: &Slabs, checkpoints, kv| {
        slabs.holds(std::slice::from_ref(&arena), &pages(checkpoints, kv))
    };

    assert!(holds(&slabs, 16, 0));
    assert!(!holds(&slabs, 17, 0));
    assert!(holds(&slabs, 12, 99));
    assert!(!holds(&slabs, 13, 99));
    assert!(!holds(&slabs, 12, 100));
    assert!(
        !slabs.holds(&[], &pages(1, 0)),
        "an arena not described holds nothing"
    );

    place(&mut slabs, &mut base, CHECKPOINT, 16);
    let room = fit(&mut slabs, &mut base, KV);
    assert!(holds(&slabs, 16, 0));
    assert!(holds(&slabs, 12, 99));
    assert_eq!(fit(&mut slabs, &mut base, KV), room);
}

/// A hole fence excludes only its fenced byte ranges while leaving owned slabs above the holes
/// open to new allocations and accurately counted by both `room_native` and `room_readonly_native`.
#[test]
fn hole_fence_skips_fenced_ranges_while_keeping_owned_ranges_above_usable() {
    let arena = Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 6 * SLAB,
        pages: vec![(SLAB, SLAB)],
        granularity: SLAB,
        fenced: Vec::new(),
    };
    let mut slabs = Slabs::new_native(64, 0, vec![arena]);
    slabs.set_arena_fenced(0, vec![(2 * SLAB, 3 * SLAB), (4 * SLAB, 5 * SLAB)]);

    let query = [Room {
        arena: 0,
        bytes: SLAB,
        align: SLAB,
        enough: 6,
    }];
    assert_eq!(slabs.room_readonly_native(&query)[0].now, 4);
    assert_eq!(slabs.room_native(&query)[0].now, 4);

    let demands: Vec<Demand> = (0..5).map(|i| demand(i + 1, 0, SLAB, 64)).collect();
    let placed = slabs.allocate_native(&demands, |_| 0);
    assert_eq!(
        placed,
        vec![Some(0), Some(SLAB), Some(3 * SLAB), Some(5 * SLAB), None],
        "owned slabs 0, 1, 3, and 5 must be allocated while fenced holes 2 and 4 stay empty"
    );
}

/// `relocate_native` atomically lifts fences, caps the arena at `new_bytes`, adopts every movable
/// page in `windows` at `offset - shift`, and emits all relocation moves unbatched in one shot
/// (even when `copy_budget` is smaller than one move), while leaving pages below `new_bytes`
/// untouched and preventing new allocations from colliding with adopted destinations.
#[test]
fn relocate_native_adopts_destinations_and_emits_all_moves_unbatched() {
    let page_bytes = 512 * KIB;
    let arena = Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 6 * SLAB,
        pages: vec![(page_bytes, page_bytes)],
        granularity: SLAB,
        fenced: Vec::new(),
    };
    let mut slabs = Slabs::new_native(64, page_bytes, vec![arena]);
    slabs.set_arena_fenced(0, vec![(2 * SLAB, 3 * SLAB), (4 * SLAB, 5 * SLAB)]);

    // Fill owned slabs 0, 1, 3, and 5 (4 pages per 2 MiB slab = 16 pages total).
    let fill: Vec<Demand> = (0..16).map(|i| demand(i + 1, 0, page_bytes, 64)).collect();
    let placed = slabs.allocate_native(&fill, |_| 0);
    assert!(placed.iter().all(Option::is_some));
    let slab5_pages: Vec<u64> = placed
        .iter()
        .flatten()
        .copied()
        .filter(|&off| off >= 5 * SLAB)
        .collect();
    assert_eq!(slab5_pages.len(), 4);

    // Relocate slab 5 -> slab 2 (`shift = 3 * SLAB`) with `new_bytes = 4 * SLAB`.
    let moves = slabs.relocate_native(0, 4 * SLAB, &[(5 * SLAB, 6 * SLAB, 3 * SLAB)]);
    assert_eq!(
        moves.len(),
        4,
        "all 4 pages in slab 5 must be emitted in one batch despite copy_budget = 1 page"
    );
    for mv in &moves {
        assert!(mv.page.offset >= 5 * SLAB && mv.page.end() <= 6 * SLAB);
        assert_eq!(
            mv.to,
            Location::Page(Page {
                arena: 0,
                offset: mv.page.offset - 3 * SLAB,
                bytes: page_bytes,
            })
        );
    }

    // All 4 owned slabs (0, 1, 2 adopted, 3) are now full, so a new allocation must NOT collide
    // with the pre-adopted destinations in slab 2 or land past `4 * SLAB`.
    assert_eq!(
        slabs.allocate_native(&[demand(99, 0, page_bytes, 64)], |_| 0),
        vec![None]
    );
    assert_eq!(slabs.count_pages_past(0, 4 * SLAB), 4);

    // Simulating a rejected destination and requeueing preserves ownership cleanly.
    let first_src = moves[0].page;
    let Location::Page(first_dst) = moves[0].to else {
        panic!("expected arena destination");
    };
    slabs.deallocate_native(&[first_dst]);
    assert!(slabs.requeue_relocation_native(first_src, first_dst));
    assert_eq!(
        slabs.allocate_native(&[demand(100, 0, page_bytes, 64)], |_| 0),
        vec![None]
    );

    // Freeing all 4 source pages drains everything past `4 * SLAB`.
    let sources: Vec<Page> = moves.iter().map(|m| m.page).collect();
    slabs.deallocate_native(&sources);
    assert_eq!(slabs.count_pages_past(0, 4 * SLAB), 0);
}
