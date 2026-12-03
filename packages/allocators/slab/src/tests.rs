//! The slab allocator through its interface, over a test base that states the arena, the pages
//! it holds and the request records.

use evoserve::allocator::{Allocator, Arena, Demand, Location, Medium, Page, Room};
use evoserve::request::{Request, RequestId};
use evoserve_testing::{Base, Record};

use super::{SLAB, Slabs};

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;

/// A base whose host has one device arena of `slabs` slabs.
fn base(slabs: u64) -> Base {
    let mut base = Base::default();
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: slabs * SLAB,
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
        base.run(|| slabs.room(&[asked]))[0]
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
