/// Shared GPU hardware-fault probe helpers for `storage::pool` tests (`per_page`, `tables`,
/// `mod`), avoiding duplicated inline PTX and subprocess harness boilerplate.
pub(super) mod fault_probe {
    use std::ffi::c_void;

    use platform::{Device, DeviceId, LaunchConfig, Library, Stream};

    const PROBE_PTX: &[u8] = b"\
.version 7.0
.target sm_80
.address_size 64

.visible .entry write_u8(.param .u64 p_dst, .param .u32 p_val)
{
    .reg .b64 %rd0;
    .reg .b32 %r0;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u32 %r0, [p_val];
    st.global.u8 [%rd0], %r0;
    ret;
}

.visible .entry write_u32(.param .u64 p_dst, .param .u32 p_val)
{
    .reg .b64 %rd0;
    .reg .b32 %r0;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u32 %r0, [p_val];
    st.global.u32 [%rd0], %r0;
    ret;
}

.visible .entry read_u32(.param .u64 p_src, .param .u64 p_dst)
{
    .reg .b64 %rd0, %rd1;
    .reg .b32 %r0;
    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    ld.global.u32 %r0, [%rd0];
    st.global.u32 [%rd1], %r0;
    ret;
}
";

    fn launch_two(
        background: &platform::Background,
        device: DeviceId,
        stream: &Stream,
        entry: &str,
        mut params: [*mut c_void; 2],
    ) -> platform::Result<()> {
        let handle = Device::new(device)?;
        let lib = Library::load(background, &handle, PROBE_PTX)?;
        let kernel = lib.kernel(entry)?;
        // SAFETY: callers supply exact two-parameter tuples matching `PROBE_PTX`.
        unsafe {
            kernel.launch_ex(
                stream,
                &LaunchConfig::new([1, 1, 1], [1, 1, 1]),
                &mut params,
            )
        }?;
        stream.synchronize()
    }

    pub(crate) fn write_u8(
        background: &platform::Background,
        device: DeviceId,
        stream: &Stream,
        mut addr: u64,
        mut val: u32,
    ) -> platform::Result<()> {
        let params = [
            std::ptr::from_mut(&mut addr).cast(),
            std::ptr::from_mut(&mut val).cast(),
        ];
        launch_two(background, device, stream, "write_u8", params)
    }

    pub(crate) fn write_u32(
        background: &platform::Background,
        device: DeviceId,
        stream: &Stream,
        mut addr: u64,
        mut val: u32,
    ) -> platform::Result<()> {
        let params = [
            std::ptr::from_mut(&mut addr).cast(),
            std::ptr::from_mut(&mut val).cast(),
        ];
        launch_two(background, device, stream, "write_u32", params)
    }

    pub(crate) fn read_u32(
        background: &platform::Background,
        device: DeviceId,
        stream: &Stream,
        mut src: u64,
        mut dst: u64,
    ) -> platform::Result<()> {
        let params = [
            std::ptr::from_mut(&mut src).cast(),
            std::ptr::from_mut(&mut dst).cast(),
        ];
        launch_two(background, device, stream, "read_u32", params)
    }

    pub(crate) fn assert_illegal_address(err: platform::Error, label: &str) {
        match err {
            platform::Error::Driver { code: 700, .. } => {}
            other => panic!("{label}: expected CUDA_ERROR_ILLEGAL_ADDRESS (700), got {other:?}"),
        }
    }

    pub(crate) fn run_child(test_name: &str, mode_env: &str, mode: &str) {
        let exe = std::env::current_exe().expect("current test binary");
        let output = std::process::Command::new(exe)
            .arg("--exact")
            .arg(test_name)
            .arg("--ignored")
            .arg("--nocapture")
            .env(mode_env, mode)
            .output()
            .expect("spawn child test process");
        assert!(
            output.status.success(),
            "child {test_name} ({mode}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}

use platform::Background;
use tensor::DType;

use storage::runtime::Page;

use super::{KvStorage, PageTable, PendingEntry, StepCounts, meta_arena};
use crate::storage::context::{ContextLayout, StateField};

/// The arena of a model that keeps a recurrent state of two layers of one field each, laid
/// out for strided steps of `tokens` tokens.
fn arena(tokens: u32) -> KvStorage {
    let field = StateField {
        name: "conv".to_owned(),
        dtype: DType::BF16,
        dims: vec![2, 128],
    };
    let state = ContextLayout::overwritten("state", 0, vec![vec![field]; 2]);
    meta_arena(
        &[state],
        (64, DType::BF16),
        (4, 2),
        StepCounts { pages: tokens },
    )
    .unwrap()
}

/// The arena of Ergo's two appended attention contexts, a full one and a sliding-window
/// one, stored in E4M3, beside a recurrent state of one layer, laid out for strided steps of
/// `tokens` tokens: the state's step pages follow the region, sized by `tokens`.
fn windowed_arena(tokens: u32) -> KvStorage {
    let planes = || {
        ["keys", "values"]
            .map(|name| StateField {
                name: name.to_owned(),
                dtype: DType::BF16,
                dims: vec![1, 128],
            })
            .to_vec()
    };
    let full = ContextLayout::appended_planes("full", (0, 512), 2, planes());
    let window = ContextLayout::appended_planes("window", (128, 512), 2, planes());
    let field = StateField {
        name: "conv".to_owned(),
        dtype: DType::BF16,
        dims: vec![2, 128],
    };
    let state = ContextLayout::overwritten("state", 0, vec![vec![field]]);
    meta_arena(
        &[full, window, state],
        (64, DType::F8E4M3),
        (4, 2),
        StepCounts { pages: tokens },
    )
    .unwrap()
}

/// Every appended class's written flags and E4M3 scales span the region's page indices
/// alone, whatever step pages follow the region: two epochs of one region laid out for
/// steps of different widths state one shape of per-page state, so the state one epoch
/// keeps of the pages they share is the state the other maps, the sliding-window class's
/// as the full one's.
#[test]
fn per_page_state_spans_the_region_whatever_step_pages_follow_it() {
    let (narrow, wide) = (windowed_arena(4), windowed_arena(1 << 16));
    assert_eq!(narrow.arena.region_bytes(), wide.arena.region_bytes());
    assert!(
        narrow.arena.bytes() < wide.arena.bytes(),
        "the wider steps lay out more step pages after the region"
    );

    let classes: Vec<(u8, u64)> = narrow
        .config
        .layout
        .appended()
        .map(|(class, appended)| (class, appended.align))
        .collect();
    assert_eq!(classes.len(), 2, "the full and the sliding-window class");
    for (class, align) in classes {
        let indices = (narrow.arena.region_bytes() / align) as usize;
        for cache in [&narrow, &wide] {
            let blocks = cache.blocks(class).unwrap();
            let (_, written, scale) = blocks.field(0, "keys").unwrap();
            assert_eq!(
                written.shape().dims(),
                [indices],
                "class {class}'s written flags"
            );
            let scale = scale.expect("an E4M3 field's pages hold scales");
            assert_eq!(
                scale.shape().dims(),
                [indices],
                "class {class}'s key scales"
            );
        }
    }
}

/// Step pages a shape holds of its own lie past every byte of the arena, inside the view its
/// forwards address them through, one page per field and token, none overlapping another;
/// the arena's own step pages keep the counts it was laid out for.
#[test]
fn a_shape_s_own_step_pages_lie_past_the_arena_in_the_view_it_addresses() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let cache = arena(4);
        let tokens = 16;
        let pages = cache
            .shape_pages(background, StepCounts { pages: tokens }, false, None)
            .unwrap();

        let fields: Vec<u64> = cache
            .layout()
            .fields
            .iter()
            .map(|page| page.bytes)
            .collect();
        assert_eq!(fields.len(), 2);
        let arena_end = cache.view().bytes();
        let view = pages.view();
        assert!(view.bytes() > arena_end);
        assert!(pages.bytes() > 0);

        // Every spare page as `(first byte, bytes)` of the arena, field by field.
        let spares = pages.spares(tokens).unwrap();
        assert_eq!(spares.len(), fields.len() * tokens as usize);
        let mut held: Vec<(u64, u64)> = Vec::new();
        for (field, bytes) in fields.iter().enumerate() {
            let at = field * tokens as usize;
            for offset in &spares[at..at + tokens as usize] {
                held.push((*offset as u64, *bytes));
            }
        }
        held.sort_unstable();
        for (first, bytes) in &held {
            assert!(
                *first >= arena_end,
                "a page at {first} within the arena's bytes"
            );
            assert!(
                first + bytes <= view.bytes(),
                "a page at {first} past the view"
            );
        }
        for pair in held.windows(2) {
            assert!(pair[0].0 + pair[0].1 <= pair[1].0, "{pair:?} overlap");
        }

        // The shape's pages hold its counts and no more; the arena's hold what it laid out.
        assert!(pages.spares(tokens + 1).is_none());
        assert!(cache.spares(4).is_some());
        assert!(cache.spares(tokens).is_none());
        assert_eq!(cache.step_counts().pages, 4);
    });
}

/// The tables never name a page past the arena's held extent: a change whose block reaches
/// past it is refused with every change beside it, and nothing is written; a block inside it
/// is written.
#[test]
fn a_change_of_a_page_past_the_held_extent_is_refused_and_writes_nothing() {
    let mut cache = arena(4);
    let extent = cache.extent().bytes();
    // An arena that does not split holds its whole region.
    assert_eq!(extent, cache.arena.region_bytes());
    let (class, block) = cache
        .layout()
        .overwritten()
        .map(|(class, overwritten)| (class, overwritten.bytes))
        .next()
        .unwrap();
    let page0 = [Page {
        arena: 0,
        offset: 0,
        bytes: block,
    }];
    let page_past = [Page {
        arena: 0,
        offset: extent,
        bytes: block,
    }];
    fn entry(slot: u32, class: u8, pages: &[Page]) -> PendingEntry<'_> {
        PendingEntry {
            imported: false,
            slot,
            class,
            position: 0,
            pages,
            reset: false,
            writable: true,
        }
    }

    // The arena's first block, then the block at the extent: the step pages' bytes, which no
    // table names.
    let refused = cache.sync_entries([entry(1, class, &page0), entry(2, class, &page_past)], None);
    assert!(refused.is_err());
    assert_eq!(cache.tables.live(1, 0).unwrap(), None);
    assert_eq!(cache.tables.live(2, 0).unwrap(), None);

    cache.sync_entries([entry(1, class, &page0)], None).unwrap();
    assert_eq!(cache.tables.live(1, 0).unwrap(), Some(0));
}

/// End-to-end GPU test of `KvStorage::open` backed by single-slot protected `DeviceTables`
/// (`DualMapping`) and `PerPage`: verifies exact mapped bytes, `sync_entries` flag resets,
/// `move_pages` metadata copy, and `poison_arena`.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn kv_storage_open_runs_protected_tables_and_per_page_end_to_end_on_gpu() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let device = platform::DeviceId(0);
        let stream = platform::Stream::with_least_priority(device).unwrap();
        let g = platform::DualMapping::granularity(background, device).unwrap();

        let field = |name: &str| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 256],
        };
        let keys =
            ContextLayout::appended_planes("kv", (0, 0), 2, vec![field("keys"), field("values")]);
        let layout =
            std::sync::Arc::new(super::CacheLayout::new(&[keys], 64, DType::BF16).unwrap());
        let config = super::KvCacheConfig {
            layout: std::sync::Arc::clone(&layout),
            units: 4,
            unit_bytes: g as u64,
            slots: 2,
            width: 4,
            segments: None,
            step: StepCounts::default(),
            queue_depth: 2,
            write_protection: proto::config::WriteProtection::Always,
        };
        let mut cache = KvStorage::open(
            background,
            config,
            (device, &[], 1),
            &crate::storage::exclusive::LocalStorage::default(),
            &stream,
        )
        .unwrap();
        cache
            .set_regions(super::CacheRegions {
                arena: 0,
                arena_ro: Some(1),
                host: vec![None],
            })
            .unwrap();

        assert!(cache.is_table_dual_protected());
        assert_eq!(cache.tables().mapped_bytes(), g);
        assert_eq!(cache.per_page_mapped_bytes(), g);
        assert!(cache.per_page_layout(0).unwrap().indices() > 0);

        let blocks = cache.blocks(0).unwrap();
        let (_, written, _) = blocks.field(0, "values").unwrap();
        let w_op = ops::operand(&written).unwrap();
        let w_lease = w_op.lease().unwrap();

        let appended = layout.appended().next().unwrap().1;
        let base_idx = (cache.arena.mut_va_start() / appended.align) as usize;
        // Mark mutable pages base_idx..base_idx+8 written, then apply a placement at page 1 (2
        // layers -> pages base_idx+1 and base_idx+2).
        drop(cache.mark_pages_written(0, base_idx, 8, &stream).unwrap());
        let block = |first: u64| Page {
            arena: 0,
            offset: first * appended.align,
            bytes: appended.block_bytes(),
        };
        let placed_pages = [block(1)];
        let placed = PendingEntry {
            slot: 1,
            class: 0,
            position: 0,
            pages: &placed_pages,
            reset: true,
            imported: false,
            writable: true,
        };
        cache.sync_entries([placed], Some(&stream)).unwrap();
        stream.synchronize().unwrap();

        let mut flags = [0_u8; 8];
        platform::copy_to_host(
            background,
            &mut flags,
            &w_lease.slice(base_idx as u64, 8).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(flags, [1, 0, 0, 1, 1, 1, 1, 1]);

        // Move block from page 4 (flags [1, 1]) to page 1 (flags [0, 0]): metadata follows move.
        cache
            .move_pages(&[(block(4), block(1))], Some(&stream))
            .unwrap()
            .unwrap()
            .wait()
            .unwrap();
        platform::copy_to_host(
            background,
            &mut flags,
            &w_lease.slice(base_idx as u64, 8).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(flags, [1, 1, 1, 1, 1, 1, 1, 1]);

        cache.poison_arena(&stream, 0x7FC0_0000, &[]).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(
            read_arena_bytes(background, &cache, cache.arena.mut_va_start(), 4, &stream),
            0x7FC0_0000_u32.to_le_bytes()
        );
        platform::copy_to_host(
            background,
            &mut flags,
            &w_lease.slice(base_idx as u64, 8).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(flags, [0_u8; 8]);
    });
}

/// Dual-arena (`write_protection = "always"`) partitions one contiguous `VA_ARENA_BASE` into
/// `[ImmutableArena | GuardPage | MutableArena]`, translating `arena_ro` to `[0, region)` and
/// `arena_rw` to `[region + guard, 2*region + guard)` across both appended KV and overwritten
/// gated-delta classes while enforcing the uncommitted-trial publication barrier.
#[test]
fn dual_arena_meta_layout_translates_ro_and_rw_and_enforces_trial_publish_barrier() {
    use proto::config::WriteProtection;

    let kv_field = |name: &str| StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims: vec![2, 256],
    };
    let kv =
        ContextLayout::appended_planes("kv", (0, 0), 1, vec![kv_field("keys"), kv_field("values")]);
    let delta = ContextLayout::overwritten(
        "gdn",
        0,
        vec![vec![StateField {
            name: "recurrent".to_owned(),
            dtype: DType::F32,
            dims: vec![2, 128],
        }]],
    );
    let layout =
        std::sync::Arc::new(super::CacheLayout::new(&[kv, delta], 64, DType::BF16).unwrap());
    let unit = super::layout::MAX_ALIGN;
    let units = 4;
    let config = super::KvCacheConfig {
        layout: std::sync::Arc::clone(&layout),
        units,
        unit_bytes: unit,
        slots: 2,
        width: 4,
        segments: None,
        step: StepCounts { pages: 4 },
        queue_depth: 2,
        write_protection: WriteProtection::Always,
    };
    let mut cache = KvStorage::meta(config).unwrap();
    cache
        .set_regions(super::CacheRegions {
            arena: 0,
            arena_ro: Some(1),
            host: vec![None, None],
        })
        .unwrap();

    let region_bytes = u64::from(units) * unit;
    let guard = cache.guard_bytes();
    assert_eq!(guard, super::layout::MAX_ALIGN);
    assert_eq!(cache.mutable_base_offset(), region_bytes + guard);
    assert!(cache.holds(0) && cache.holds(1));

    let app = layout.appended().next().unwrap().1;
    let kv_bytes = app.block_bytes();
    let kv_align = app.align;
    let ro_page = Page {
        arena: 1,
        offset: kv_align,
        bytes: kv_bytes,
    };
    let rw_page = Page {
        arena: 0,
        offset: 2 * kv_align,
        bytes: kv_bytes,
    };
    let ro_pages = [ro_page];
    let rw_pages = [rw_page];
    cache
        .sync_entries(
            [
                PendingEntry {
                    slot: 1,
                    class: 0,
                    position: 0,
                    pages: &ro_pages,
                    reset: false,
                    imported: false,
                    writable: false,
                },
                PendingEntry {
                    slot: 1,
                    class: 0,
                    position: 1,
                    pages: &rw_pages,
                    reset: true,
                    imported: false,
                    writable: true,
                },
            ],
            None,
        )
        .unwrap();

    let host_pages = cache.tables().host_pages(0);
    // Slot 1 -> row 0, width 4: pos 0 maps into ImmutableArena (`1`), pos 1 into MutableArena.
    assert_eq!(host_pages[0], 1);
    assert_eq!(
        host_pages[1],
        ((cache.mutable_base_offset() + 2 * kv_align) / kv_align) as u32
    );

    // Both same-subregion and cross-subregion moves succeed through `move_pages`; trial
    // isolation is enforced upstream in core `Contexts::publishing = false`.
    assert!(cache.move_pages(&[(rw_page, rw_page)], None).is_ok());
    assert!(cache.move_pages(&[(ro_page, ro_page)], None).is_ok());
    assert!(cache.move_pages(&[(rw_page, ro_page)], None).is_ok());
}

/// A host copy of a block holds it whole. In an arena whose attention class stores its keys and
/// values in E4M3 (two layers' pages of 16384 bytes, a block of 32768) and whose recurrent state
/// keeps BF16, a copy of an attention block to its host region writes a unit of the block's bytes
/// and its four scales padded to 256 bytes: a unit of the block's bytes alone is refused, and a
/// unit of both goes on to the host tier, which this arena does not map. The state's host copy
/// is its block's bytes.
#[test]
fn a_host_copy_of_an_e4m3_block_holds_its_pages_and_scales() {
    let mut cache = windowed_arena(4);
    // `windowed_arena` has class 0 (E4M3 full), class 1 (E4M3 window), class 2 (BF16 state).
    cache
        .set_regions(super::CacheRegions {
            arena: 0,
            arena_ro: None,
            host: vec![Some(10), Some(11), Some(12)],
        })
        .unwrap();

    let block = Page {
        arena: 0,
        offset: 0,
        bytes: 32768,
    };
    let unit = |region, bytes| Page {
        arena: region,
        offset: 0,
        bytes,
    };

    let pages_only = cache
        .copy(&[(block, unit(10, 32768))], None, None)
        .expect_err("a unit of the block's bytes alone holds no scale");
    assert!(
        matches!(pages_only, crate::error::Error::Invalid(_)),
        "a host unit without the block's scales is refused, got {pages_only:?}"
    );
    let loaded = cache
        .copy(&[(unit(10, 32768 + 256), block)], None, None)
        .expect_err("the arena maps no host tier");
    assert!(
        matches!(loaded, crate::error::Error::State(_)),
        "a unit of the block's pages and scales reaches the host tier, got {loaded:?}"
    );

    let state = Page {
        arena: 0,
        offset: 0,
        bytes: 512,
    };
    let unscaled = cache
        .copy(&[(state, unit(12, 512))], None, None)
        .expect_err("the arena maps no host tier");
    assert!(
        matches!(unscaled, crate::error::Error::State(_)),
        "the state's host copy is its block's bytes, got {unscaled:?}"
    );
}

/// End-to-end dual-arena `PageTable -> KvStorage::sync_host` regression test covering the
/// Stage 3 `precopy + prefix_seed` flow (`WriteProtection::Always`): multi-slot imports moved
/// from `MutableArena` into `ImmutableArena` and direct `ImmutableArena` imports synchronize
/// read-only without error, while `sync_entries` continues to refuse any forged writable entry
/// targeting `ImmutableArena`.
#[test]
fn dual_arena_sync_host_accepts_imported_blocks_moved_to_immutable_and_direct_ro_imports() {
    use proto::config::WriteProtection;
    use storage::runtime::{
        Completion, GroupId, Lender, Location, OwnerId, Request, RequestId, TransportCode,
    };

    const ARENA_RW: u8 = 0;
    const ARENA_RO: u8 = 2;

    let kv_field = |name: &str| StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims: vec![2, 256],
    };
    let kv =
        ContextLayout::appended_planes("kv", (0, 0), 1, vec![kv_field("keys"), kv_field("values")]);
    let layout = std::sync::Arc::new(super::CacheLayout::new(&[kv], 64, DType::BF16).unwrap());
    let unit = super::layout::MAX_ALIGN;
    let units = 4;
    let config = super::KvCacheConfig {
        layout: std::sync::Arc::clone(&layout),
        units,
        unit_bytes: unit,
        slots: 3,
        width: 4,
        segments: None,
        step: StepCounts { pages: 4 },
        queue_depth: 2,
        write_protection: WriteProtection::Always,
    };
    let mut cache = KvStorage::meta(config).unwrap();
    cache
        .set_regions(super::CacheRegions {
            arena: ARENA_RW,
            arena_ro: Some(ARENA_RO),
            host: vec![None],
        })
        .unwrap();

    let app = layout.appended().next().unwrap().1;
    let kv_bytes = app.block_bytes();
    let kv_align = app.align;
    let rw_page = Page {
        arena: u32::from(ARENA_RW),
        offset: kv_align,
        bytes: kv_bytes,
    };
    let ro_page = Page {
        arena: u32::from(ARENA_RO),
        offset: 0,
        bytes: kv_bytes,
    };

    let mut host = super::PageTable::new(GroupId(0), &[(ARENA_RW, unit), (ARENA_RO, unit)], &[1])
        .with_immutable_regions(&[ARENA_RO]);

    for slot in 1..=3 {
        host.map(
            slot,
            RequestId(u64::from(slot)),
            Some(&Request::Attach {
                owner: OwnerId(u64::from(slot)),
                group: GroupId(0),
            }),
            &Completion::Attached { slot },
        )
        .unwrap();
    }

    let import = |owner: u64| Request::Import {
        owner: OwnerId(owner),
        tables: vec![(0, 0, 1)],
        lender: Lender {
            endpoint: None,
            session: 42,
            owner: OwnerId(owner),
        },
        follow: false,
        transport: TransportCode(0),
        trace: 0,
    };

    // Slots 1 and 2 import the same deduplicated block in `ARENA_RW`, then a dual-arena
    // publication move relocates it to `ARENA_RO` (offset 0).
    for slot in 1..=2 {
        host.map(
            slot,
            RequestId(10 + u64::from(slot)),
            Some(&import(u64::from(slot))),
            &Completion::Imported {
                pages: vec![rw_page],
            },
        )
        .unwrap();
    }
    host.map(
        u32::MAX,
        RequestId(0),
        None,
        &Completion::Move {
            id: 1,
            page: rw_page,
            to: Location::Page(ro_page),
            after: vec![],
        },
    )
    .unwrap();
    let moves = host.start_moves(u64::MAX, u64::MAX);
    host.moved(&moves[0], true);

    // Slot 3 imports directly against `ARENA_RO`.
    host.map(
        3,
        RequestId(13),
        Some(&import(3)),
        &Completion::Imported {
            pages: vec![ro_page],
        },
    )
    .unwrap();

    // Synchronizing the host authority into dual-arena `KvStorage` succeeds cleanly.
    cache.sync_tables(&host, None).unwrap();
    host.mark_written();

    // The hardware read-only guard in `sync_entries` remains strictly enforced.
    let forged = [ro_page];
    let refused = cache.sync_entries(
        [PendingEntry {
            slot: 1,
            class: 0,
            position: 0,
            pages: &forged,
            reset: false,
            imported: false,
            writable: true,
        }],
        None,
    );
    assert!(
        refused.is_err(),
        "hardware read-only guard must still refuse writable entries targeting ImmutableArena"
    );
}

/// Hybrid full-attention + gated-delta layout used by the Layer 3 GPU tests.
fn hybrid_gpu_layout() -> std::sync::Arc<super::CacheLayout> {
    let kv_field = |name: &str| StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims: vec![2, 256],
    };
    let kv =
        ContextLayout::appended_planes("kv", (0, 0), 2, vec![kv_field("keys"), kv_field("values")]);
    let delta = ContextLayout::overwritten(
        "gdn",
        0,
        vec![vec![StateField {
            name: "recurrent".to_owned(),
            dtype: DType::F32,
            dims: vec![4, 128],
        }]],
    );
    std::sync::Arc::new(super::CacheLayout::new(&[kv, delta], 64, DType::BF16).unwrap())
}

fn read_arena_bytes(
    background: &Background,
    cache: &KvStorage,
    unified_offset: u64,
    len: usize,
    stream: &platform::Stream,
) -> Vec<u8> {
    let mut out = vec![0_u8; len];
    let lease = cache.arena.range(unified_offset, len as u64).unwrap();
    platform::copy_to_host(background, &mut out, &lease, stream).unwrap();
    out
}

fn write_arena_bytes(
    background: &Background,
    cache: &KvStorage,
    unified_offset: u64,
    bytes: &[u8],
    stream: &platform::Stream,
) {
    let lease = cache
        .arena
        .range(unified_offset, bytes.len() as u64)
        .unwrap();
    platform::copy_from_host(background, &lease, bytes, stream)
        .unwrap()
        .wait()
        .unwrap();
}

/// End-to-end GPU test of `write_protection = "always"`:
/// - Contiguous `[ImmutableArena | GuardPage | MutableArena]` conserving exact physical HBM;
/// - `Publisher` locked to `SmCopier` (pdl=false, `E_ready`/`E_published`, WAW overlap drain,
///   uncommitted-trial publish barrier, `PerPage` metadata move);
/// - Soft-fault checkpoint restore via `copy_states` (`ImmutableArena` -> `MutableArena`);
/// - Dynamic 2 MiB physical segment migration (`RoToRw` and `RwToRo`) with zero HBM churn;
/// - Sub-region `detach_release` + `prepare_wake`/`commit_wake`.
///
/// Live `StorageServer` zero-copy hard-fault re-import across worker respawn is verified in
/// `tests/it/memory.rs::dual_arena_hard_fault_respawn_reimports_immutable_arena_zero_copy_on_gpu`.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn dual_arena_always_mode_publishes_via_sm_copier_and_migrates_2mib_on_gpu() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use proto::config::WriteProtection;

        let device = platform::DeviceId(0);
        let stream = platform::Stream::with_least_priority(device).unwrap();
        let granularity = platform::DualMapping::granularity(background, device).unwrap() as u64;
        let layout = hybrid_gpu_layout();
        let units = 8_u32;

        let config = super::KvCacheConfig {
            layout: std::sync::Arc::clone(&layout),
            units,
            unit_bytes: granularity,
            slots: 2,
            width: 8,
            segments: None,
            step: StepCounts { pages: 4 },
            queue_depth: 2,
            write_protection: WriteProtection::Always,
        };
        let storage = crate::storage::exclusive::LocalStorage::default();
        // With `initial_rw_segments = None` and no explicit segment table, `KvStorage::open` reserves
        // only 1 initial `MutableArena` segment and maps the remaining `units - 1` into
        // `ImmutableArena` (no hardcoded 50% split cap).
        {
            let default_cache = KvStorage::open(
                background,
                config.clone(),
                (device, &[], 1),
                &storage,
                &stream,
            )
            .unwrap();
            assert!(default_cache.is_table_dual_protected());
            assert_eq!(default_cache.dual_held_segments(), Some((7, 1)));
        }

        // Open with 4 owned `MutableArena` segments (`(4, 4)`) so multi-segment RW writes,
        // `RoToRw`/`RwToRo` migrations, and owned-RW `prepare_releases`/`prepare_wake` all operate on
        // owned segments 0..4.
        let mut cache = KvStorage::open_with_rw(
            background,
            config,
            (Some(4), None, None),
            (device, &[], 1),
            &storage,
            &stream,
        )
        .unwrap();
        cache
            .set_regions(super::CacheRegions {
                arena: 0,
                arena_ro: Some(1),
                host: vec![None, None],
            })
            .unwrap();

        assert!(cache.is_table_dual_protected());
        assert_eq!(cache.dual_held_segments(), Some((4, 4)));
        assert_eq!(cache.guard_bytes(), granularity);
        let mut_base = cache.mutable_base_offset();
        assert_eq!(mut_base, u64::from(units) * granularity + granularity);

        let app = layout.appended().next().unwrap().1;
        let ovw = layout.overwritten().next().unwrap().1;
        let kv_bytes = app.block_bytes();
        let kv_align = app.align;
        let gdn_bytes = ovw.bytes;

        let kv_src = Page {
            arena: 0,
            offset: kv_align,
            bytes: kv_bytes,
        };
        let kv_dst = Page {
            arena: 1,
            offset: kv_align,
            bytes: kv_bytes,
        };
        let gdn_src = Page {
            arena: 0,
            offset: granularity,
            bytes: gdn_bytes,
        };
        let gdn_dst = Page {
            arena: 1,
            offset: granularity,
            bytes: gdn_bytes,
        };

        let kv_pat1 = vec![0x5Au8; kv_bytes as usize];
        let gdn_pat = vec![0xA5u8; gdn_bytes as usize];
        write_arena_bytes(
            background,
            &cache,
            mut_base + kv_src.offset,
            &kv_pat1,
            &stream,
        );
        write_arena_bytes(
            background,
            &cache,
            mut_base + gdn_src.offset,
            &gdn_pat,
            &stream,
        );

        // Mark written flags on `kv_src`'s pages in MutableArena via PerPage write path.
        let src_first_page = (mut_base + kv_src.offset) / kv_align;
        let dst_first_page = kv_dst.offset / kv_align;
        cache
            .mark_pages_written(0, src_first_page as usize, 2, &stream)
            .unwrap()
            .wait()
            .unwrap();

        // Publish both KV block and gated-delta checkpoint into ImmutableArena via SmCopier.
        cache
            .move_pages(&[(kv_src, kv_dst), (gdn_src, gdn_dst)], Some(&stream))
            .unwrap()
            .unwrap()
            .wait()
            .unwrap();

        // Bit-exact readback via ImmutableArena kernel-RO VA + PerPage written flag propagated.
        assert_eq!(
            read_arena_bytes(
                background,
                &cache,
                kv_dst.offset,
                kv_bytes as usize,
                &stream
            ),
            kv_pat1
        );
        assert_eq!(
            read_arena_bytes(
                background,
                &cache,
                gdn_dst.offset,
                gdn_bytes as usize,
                &stream
            ),
            gdn_pat
        );
        let mut dst_flags = [0_u8; 2];
        let blocks = cache.blocks(0).unwrap();
        let (_, written, _) = blocks.field(0, "values").unwrap();
        let w_op = ops::operand(&written).unwrap();
        let w_ro = w_op.lease().unwrap();
        platform::copy_to_host(
            background,
            &mut dst_flags,
            &w_ro.slice(dst_first_page, 2).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(dst_flags, [1, 1]);

        // Second overwrite publish to the same ImmutableArena destination on the compute stream.
        let kv_pat2 = vec![0x3Cu8; kv_bytes as usize];
        write_arena_bytes(
            background,
            &cache,
            mut_base + kv_src.offset,
            &kv_pat2,
            &stream,
        );
        cache
            .move_pages(&[(kv_src, kv_dst)], Some(&stream))
            .unwrap()
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(
            read_arena_bytes(
                background,
                &cache,
                kv_dst.offset,
                kv_bytes as usize,
                &stream
            ),
            kv_pat2
        );

        // Soft-fault checkpoint restore: copy ImmutableArena gated-delta checkpoint -> MutableArena live.
        let gdn_align = layout.fields[0].align;
        let gdn_live = Page {
            arena: 0,
            offset: granularity + gdn_bytes.next_multiple_of(gdn_align),
            bytes: gdn_bytes,
        };
        cache
            .copy_states(&[(vec![gdn_dst], vec![gdn_live])], Some(&stream))
            .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(
            read_arena_bytes(
                background,
                &cache,
                mut_base + gdn_live.offset,
                gdn_bytes as usize,
                &stream
            ),
            gdn_pat
        );

        // Dynamic 2 MiB physical segment migration RoToRw (4,4 -> 3,5) then RwToRo (3,5 -> 4,4)
        // via the production two-phase retire path.
        cache
            .begin_migrate_segments(hlse_core::dual_pool::MigrateDir::RoToRw, 1)
            .unwrap();
        cache.wait_dual_retire_drained().unwrap();
        let (ro, rw) = cache.complete_dual_retire(background, &stream).unwrap();
        assert_eq!((ro, rw), (3, 5));
        let mig_rw_off = mut_base + 4 * granularity;
        let mig_pat = vec![0x77u8; 4096];
        write_arena_bytes(background, &cache, mig_rw_off, &mig_pat, &stream);
        assert_eq!(
            read_arena_bytes(background, &cache, mig_rw_off, 4096, &stream),
            mig_pat
        );

        cache
            .begin_migrate_segments(hlse_core::dual_pool::MigrateDir::RwToRo, 1)
            .unwrap();
        cache.wait_dual_retire_drained().unwrap();
        let (ro, rw) = cache.complete_dual_retire(background, &stream).unwrap();
        assert_eq!((ro, rw), (4, 4));
        // Recycled physical handle migrated back into `ImmutableArena` must be zeroed so stale
        // `MutableArena` bit patterns (`0x77`) cannot survive across handle reuse.
        assert_eq!(
            read_arena_bytes(background, &cache, 3 * granularity, 4096, &stream),
            vec![0u8; 4096]
        );
        let mig_ro_dst = Page {
            arena: 1,
            offset: 3 * granularity,
            bytes: gdn_bytes,
        };
        cache
            .move_pages(&[(gdn_src, mig_ro_dst)], Some(&stream))
            .unwrap()
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(
            read_arena_bytes(
                background,
                &cache,
                mig_ro_dst.offset,
                gdn_bytes as usize,
                &stream
            ),
            gdn_pat
        );

        // Sub-region prepare_releases + SplitRelease::run + prepare_wake/commit_wake on MutableArena (arena 0).
        let cache_cell = std::sync::Arc::new(std::sync::Mutex::new(cache));
        let rel = super::KvStorage::prepare_releases(&cache_cell, &[0], 3, 1)
            .unwrap()
            .unwrap();
        // `DualPoolInput::Detach` must NOT commit until `SplitRelease::run` observes drain.
        assert_eq!(
            cache_cell.lock().unwrap().dual_held_segments(),
            Some((4, 4))
        );
        rel.run(background, &cache_cell, &storage).unwrap();
        drop(rel);
        let Ok(cache_mutex) = std::sync::Arc::try_unwrap(cache_cell) else {
            panic!("expected unique cache Arc after SplitRelease drop");
        };
        let mut cache = cache_mutex.into_inner().unwrap();
        assert_eq!(cache.dual_held_segments(), Some((4, 3)));
        let wake = cache.prepare_wake(0, Some(4)).unwrap().unwrap();
        let parked = wake.parked();
        let part_indices = wake.part_indices().to_vec();
        wake.run(background, &storage, &stream).unwrap();
        cache
            .commit_wake(0, wake.count(), parked, Some(&part_indices), None)
            .unwrap();
        assert_eq!(cache.dual_held_segments(), Some((4, 4)));
        assert!(
            read_arena_bytes(
                background,
                &cache,
                mut_base + 3 * granularity,
                4096,
                &stream
            )
            .iter()
            .all(|&b| b == 0)
        );

        // `poison_arena` handles both hardware-RO `ImmutableArena` (via `write_lease_at`) and
        // `MutableArena` (past `GuardPage`) without crossing `GuardPage`, zeroing only the active
        // runs in each sub-arena while leaving bystander words poisoned.
        cache
            .poison_arena(&stream, 0x7FC0_0000, &[(0, 64), (mut_base, 64)])
            .unwrap();
        let sampled = cache
            .read_arena_ranges(
                background,
                &[(0, 64), (64, 4), (mut_base, 64), (mut_base + 64, 4)],
                &stream,
            )
            .unwrap();
        assert!(sampled[0].iter().all(|&b| b == 0));
        assert_eq!(sampled[1], 0x7FC0_0000_u32.to_le_bytes());
        assert!(sampled[2].iter().all(|&b| b == 0));
        assert_eq!(sampled[3], 0x7FC0_0000_u32.to_le_bytes());
    });
}

/// Hardware write-protection fault proofs (subprocess-isolated so CUDA context poisoning never
/// affects sibling tests):
/// 1. Stray GPU store to `ImmutableArena` kernel VA -> `CUDA_ERROR_ILLEGAL_ADDRESS` (700);
/// 2. Stray GPU store to `GuardPage` VA -> `CUDA_ERROR_ILLEGAL_ADDRESS` (700).
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn dual_arena_immutable_and_guard_page_fault_on_stray_kernel_write_on_gpu() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use proto::config::WriteProtection;

        const ENV: &str = "HLSE_DUAL_ARENA_FAULT_MODE";
        const TEST_NAME: &str = "storage::pool::tests::dual_arena_immutable_and_guard_page_fault_on_stray_kernel_write_on_gpu";

        if let Ok(mode) = std::env::var(ENV) {
            let device = platform::DeviceId(0);
            let stream = platform::Stream::with_least_priority(device).unwrap();
            let granularity =
                platform::DualMapping::granularity(background, device).unwrap() as u64;
            let layout = hybrid_gpu_layout();
            let cache = KvStorage::open(
                background,
                super::KvCacheConfig {
                    layout,
                    units: 4,
                    unit_bytes: granularity,
                    slots: 2,
                    width: 4,
                    segments: None,
                    step: StepCounts { pages: 4 },
                    queue_depth: 2,
                    write_protection: WriteProtection::Always,
                },
                (device, &[], 1),
                &crate::storage::exclusive::LocalStorage::default(),
                &stream,
            )
            .unwrap();
            let target_addr = match mode.as_str() {
                "immutable" => cache.arena.address(0),
                "guard_page" => cache.arena.address(4 * granularity),
                other => panic!("unknown fault mode {other}"),
            };
            let err = super::fault_probe::write_u32(
                background,
                device,
                &stream,
                target_addr,
                0xDEAD_BEEF,
            )
            .expect_err("stray kernel write must fault");
            super::fault_probe::assert_illegal_address(err, &mode);
            return;
        }

        for mode in ["immutable", "guard_page"] {
            super::fault_probe::run_child(TEST_NAME, ENV, mode);
        }
    });
}

/// `write_protection = "off"` disables both KV dual-arena mapping and hardware-RO `TableRing`
/// while keeping normal `apply`, `move_pages`, `copy_states`, and `reset_arena` working.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn off_mode_disables_kv_and_table_dual_mapping_on_gpu() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use proto::config::WriteProtection;

        let device = platform::DeviceId(0);
        let stream = platform::Stream::with_least_priority(device).unwrap();
        let granularity =
            platform::DeviceAllocation::granularity(background, device).unwrap() as u64;
        let layout = hybrid_gpu_layout();

        let mut cache = KvStorage::open(
            background,
            super::KvCacheConfig {
                layout: std::sync::Arc::clone(&layout),
                units: 4,
                unit_bytes: granularity,
                slots: 2,
                width: 4,
                segments: None,
                step: StepCounts { pages: 4 },
                queue_depth: 2,
                write_protection: WriteProtection::Off,
            },
            (device, &[], 1),
            &crate::storage::exclusive::LocalStorage::default(),
            &stream,
        )
        .unwrap();
        cache
            .set_regions(super::CacheRegions {
                arena: 0,
                arena_ro: None,
                host: vec![None, None],
            })
            .unwrap();

        assert!(!cache.is_table_dual_protected());
        assert_eq!(cache.dual_held_segments(), None);
        assert_eq!(cache.guard_bytes(), 0);
        assert_eq!(cache.mutable_base_offset(), 0);

        let app = layout.appended().next().unwrap().1;
        let ovw = layout.overwritten().next().unwrap().1;
        let src_kv = Page {
            arena: 0,
            offset: 0,
            bytes: app.block_bytes(),
        };
        let dst_kv = Page {
            arena: 0,
            offset: 2 * app.align,
            bytes: app.block_bytes(),
        };
        let gdn_align = layout.fields[0].align;
        let src_state = Page {
            arena: 0,
            offset: granularity,
            bytes: ovw.bytes,
        };
        let dst_state = Page {
            arena: 0,
            offset: granularity + ovw.bytes.next_multiple_of(gdn_align),
            bytes: ovw.bytes,
        };
        let pat_kv = vec![0x99u8; src_kv.bytes as usize];
        let pat_st = vec![0x42u8; src_state.bytes as usize];
        write_arena_bytes(background, &cache, src_kv.offset, &pat_kv, &stream);
        write_arena_bytes(background, &cache, src_state.offset, &pat_st, &stream);

        cache
            .move_pages(&[(src_kv, dst_kv)], Some(&stream))
            .unwrap()
            .unwrap()
            .wait()
            .unwrap();
        cache
            .copy_states(&[(vec![src_state], vec![dst_state])], Some(&stream))
            .unwrap();
        stream.synchronize().unwrap();

        assert_eq!(
            read_arena_bytes(
                background,
                &cache,
                dst_kv.offset,
                dst_kv.bytes as usize,
                &stream
            ),
            pat_kv
        );
        assert_eq!(
            read_arena_bytes(
                background,
                &cache,
                dst_state.offset,
                dst_state.bytes as usize,
                &stream
            ),
            pat_st
        );
    });
}

/// `KvStorage::sync_entries` never maps step pages on the inference worker thread: it accepts
/// appended KV pre-copy, overwritten clears (`pages: &[]`) and overwritten placements on a slot
/// whose own chunk is mapped, refuses a placement on a slot whose chunk is not mapped with
/// `Error::Invalid` and maps nothing, and follows chunks that map and release on their own, in
/// any order, off the hot path (`StepGrowHandle::map`, `StepGrowHandle::release`).
#[test]
fn sync_entries_refuses_unmapped_step_slots_without_mapping_and_accepts_premapped_slots() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use proto::config::WriteProtection;

        // Size the recurrent state field to 96 KiB (`[32, 768]` F32) so 3 spares/slot occupy
        // 288 KiB/slot and `slots_per_step_chunk` derives `ceil(2 MiB / 288 KiB) = 8` slots/chunk
        // (20 slots -> 3 chunks of 8, 8, 4 slots) from the real VMM granule math.
        let kv_field = |name: &str| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 256],
        };
        let kv = ContextLayout::appended_planes(
            "kv",
            (0, 0),
            2,
            vec![kv_field("keys"), kv_field("values")],
        );
        let delta = ContextLayout::overwritten(
            "gdn",
            0,
            vec![vec![StateField {
                name: "recurrent".to_owned(),
                dtype: DType::F32,
                dims: vec![32, 768],
            }]],
        );
        let layout =
            std::sync::Arc::new(super::CacheLayout::new(&[kv, delta], 64, DType::BF16).unwrap());
        let unit = super::layout::MAX_ALIGN;
        let slots = 20u32;
        let spares_per_slot = 3u32;
        let config = super::KvCacheConfig {
            layout: std::sync::Arc::clone(&layout),
            units: 4,
            unit_bytes: unit,
            slots,
            width: 4,
            segments: None,
            step: StepCounts {
                pages: slots * spares_per_slot,
            },
            queue_depth: 2,
            write_protection: WriteProtection::Always,
        };

        assert!(config.fixed_bytes() >= config.step_pages().bytes());

        let mut cache = KvStorage::meta_with_step_chunks(config, Some(1)).unwrap();
        let handle = cache.step_grow_handle().unwrap();
        let chunk_lengths = handle.chunk_lengths().to_vec();
        assert_eq!(chunk_lengths.len(), 3, "20 slots -> 3 chunks (8, 8, 4)");
        assert_eq!(handle.mapped(), vec![0]);
        assert_eq!(cache.step_chunks().leading_slots(), 8);
        let (step_start, step_end) = cache.steps();
        assert_eq!(cache.extent().step_end(), step_start + chunk_lengths[0]);

        let (app_class, app) = layout.appended().next().unwrap();
        let (ovw_class, ovw) = layout.overwritten().next().unwrap();
        let kv_page = [Page {
            arena: 0,
            offset: 0,
            bytes: app.block_bytes(),
        }];
        let state_page = [Page {
            arena: 0,
            offset: 0,
            bytes: ovw.bytes,
        }];

        // Pre-copy / appended KV writes for slot 18 MUST NOT touch or map step chunks.
        cache
            .sync_entries(
                [PendingEntry {
                    imported: true,
                    slot: 18,
                    class: app_class,
                    position: 0,
                    pages: &kv_page,
                    reset: false,
                    writable: false,
                }],
                None,
            )
            .unwrap();
        assert_eq!(handle.mapped(), vec![0]);

        // Clearing an overwritten slot (`pages: &[]`) MUST NOT require mapped step chunks.
        cache
            .sync_entries(
                [PendingEntry {
                    imported: false,
                    slot: 18,
                    class: ovw_class,
                    position: 0,
                    pages: &[],
                    reset: false,
                    writable: true,
                }],
                None,
            )
            .unwrap();
        assert_eq!(handle.mapped(), vec![0]);

        // Overwritten placement in pre-mapped slot 5 (chunk 0: slots 1..=8) succeeds with 0 mapping.
        cache
            .sync_entries(
                [PendingEntry {
                    imported: false,
                    slot: 5,
                    class: ovw_class,
                    position: 0,
                    pages: &state_page,
                    reset: false,
                    writable: true,
                }],
                None,
            )
            .unwrap();
        assert_eq!(handle.mapped(), vec![0]);

        // Overwritten placement in unmapped slot 10 (chunk 1: slots 9..=16) MUST be refused cleanly
        // with `Error::Invalid` and ZERO stealth mapping on the hot path.
        let err = cache
            .sync_entries(
                [PendingEntry {
                    imported: false,
                    slot: 10,
                    class: ovw_class,
                    position: 0,
                    pages: &state_page,
                    reset: false,
                    writable: true,
                }],
                None,
            )
            .expect_err("hot path must refuse unmapped overwritten slot without demand-mapping");
        assert!(
            matches!(err, crate::error::Error::Invalid(_)),
            "expected Error::Invalid for unmapped step slot, got {err:?}"
        );
        assert_eq!(handle.mapped(), vec![0]);
        assert_eq!(cache.extent().step_end(), step_start + chunk_lengths[0]);

        // Map chunk 2 alone off the hot path: slot 19 (chunk 2) now succeeds while slot 10 (chunk 1,
        // below it) is still refused, since chunks map on their own.
        assert_eq!(handle.map(background, &[2], None).unwrap(), 1);
        assert_eq!(handle.mapped(), vec![0, 2]);
        assert_eq!(
            cache.step_chunks().mapped,
            std::collections::BTreeSet::from([0, 2])
        );
        assert_eq!(cache.extent().step_end(), step_end);
        let place = |cache: &mut KvStorage, slot: u32| {
            cache.sync_entries(
                [PendingEntry {
                    imported: false,
                    slot,
                    class: ovw_class,
                    position: 0,
                    pages: &state_page,
                    reset: false,
                    writable: true,
                }],
                None,
            )
        };
        place(&mut cache, 19).unwrap();
        assert!(matches!(
            place(&mut cache, 10),
            Err(crate::error::Error::Invalid(_))
        ));

        // Release chunk 0 while chunk 2 stays: slot 5 is refused, slot 19 still succeeds.
        assert_eq!(
            handle.release(background, &[0]).unwrap(),
            (1, chunk_lengths[0])
        );
        assert_eq!(
            cache.step_chunks().mapped,
            std::collections::BTreeSet::from([2])
        );
        assert!(matches!(
            place(&mut cache, 5),
            Err(crate::error::Error::Invalid(_))
        ));
        place(&mut cache, 19).unwrap();
        assert_eq!(handle.mapped(), vec![2]);
    });
}

#[test]
fn kv_cache_fixed_bytes_reserves_zero_static_attention_workspace() {
    use proto::config::WriteProtection;
    use tensor::DType;

    let field = |name: &str| StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims: vec![4, 128],
    };
    let kv = ContextLayout::appended_planes("kv", (0, 0), 32, vec![field("keys"), field("values")]);
    let layout = std::sync::Arc::new(super::CacheLayout::new(&[kv], 64, DType::BF16).unwrap());
    let slots = 64;
    let width = 64;
    let step = StepCounts::default();

    for write_protection in [WriteProtection::Off, WriteProtection::Always] {
        let config = super::KvCacheConfig {
            layout: std::sync::Arc::clone(&layout),
            units: 16,
            unit_bytes: super::layout::MAX_ALIGN,
            slots,
            width,
            segments: None,
            step,
            queue_depth: 2,
            write_protection,
        };
        let expected_tables = match write_protection {
            WriteProtection::Off => {
                super::tables::DeviceTables::logical_bytes(&layout, slots, width)
            }
            WriteProtection::Always => super::tables::DeviceTables::protected_bytes(
                &layout,
                slots,
                width,
                super::layout::MAX_ALIGN,
            ),
        };
        let expected_extra = match write_protection {
            WriteProtection::Off => 0,
            WriteProtection::Always => layout.per_page_bytes(super::layout::MAX_ALIGN),
        };
        assert_eq!(
            config.fixed_bytes(),
            expected_tables + expected_extra,
            "fixed_bytes must equal exact step + tables + per-page state with zero hardcoded \
             attention workspace ({write_protection:?})"
        );
        let cache =
            KvStorage::meta(config).expect("appended meta arena opens without static workspace");
        let blocks = cache.blocks(0).expect("appended class lends blocks");
        assert_eq!(blocks.layers(), 32);
    }
}

/// `KvStorage::sync_tables_locked` and `prepare_sync_entries` validate/apply host mirrors under a
/// brief `Mutex<KvStorage>` and release the lock before submission (while refusing invalid entries
/// atomically without mutating host state).
#[test]
fn sync_tables_locked_updates_host_mirror_and_releases_cache_lock_before_submission() {
    use std::sync::{Arc, Mutex};
    use storage::runtime::{
        Completion, GroupId, Lender, OwnerId, Request, RequestId, TransportCode,
    };

    let layout = hybrid_gpu_layout();
    let unit = super::layout::MAX_ALIGN;
    let config = super::KvCacheConfig {
        layout: Arc::clone(&layout),
        units: 4,
        unit_bytes: unit,
        slots: 4,
        width: 4,
        segments: None,
        step: StepCounts { pages: 12 },
        queue_depth: 2,
        write_protection: proto::config::WriteProtection::Off,
    };
    let cache = Arc::new(Mutex::new(KvStorage::meta(config).unwrap()));

    let mut host = super::PageTable::new(GroupId(0), &[(0, unit)], &[1]);
    host.map(
        1,
        RequestId(1),
        Some(&Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        }),
        &Completion::Attached { slot: 1 },
    )
    .unwrap();

    let (app_class, app) = layout.appended().next().unwrap();
    let block_bytes = app.block_bytes();
    let import_at = |pos: u32| Request::Import {
        owner: OwnerId(1),
        tables: vec![(app_class, pos, 1)],
        lender: Lender {
            endpoint: None,
            session: 1,
            owner: OwnerId(1),
        },
        follow: false,
        transport: TransportCode(0),
        trace: 0,
    };
    let valid_page = Page {
        arena: 0,
        offset: 0,
        bytes: block_bytes,
    };
    host.map(
        1,
        RequestId(2),
        Some(&import_at(0)),
        &Completion::Imported {
            pages: vec![valid_page],
        },
    )
    .unwrap();

    // `prepare_sync_entries` completes cleanly under the lock and allows immediate relocking
    // before any out-of-lock submission runs.
    let prepared = {
        let mut guard = service::lock(&cache);
        guard
            .prepare_sync_entries(host.pending(), false)
            .expect("valid pending entries prepare cleanly")
    };
    assert!(
        cache.try_lock().is_ok(),
        "Mutex<KvStorage> must be released before out-of-lock submission"
    );
    drop(prepared);

    // `sync_tables_locked` drives the full locked-prepare + unlocked-submit path.
    host.mark_written();
    let second_page = Page {
        arena: 0,
        offset: block_bytes,
        bytes: block_bytes,
    };
    host.map(
        1,
        RequestId(3),
        Some(&import_at(1)),
        &Completion::Imported {
            pages: vec![second_page],
        },
    )
    .unwrap();
    KvStorage::sync_tables_locked(&cache, &host, None).expect("sync_tables_locked succeeds");
    assert!(cache.try_lock().is_ok());

    // Out-of-bounds entry must be refused before mutating the host mirror.
    host.mark_written();
    let oob_page = Page {
        arena: 0,
        offset: 8 * unit,
        bytes: block_bytes,
    };
    host.map(
        1,
        RequestId(4),
        Some(&import_at(2)),
        &Completion::Imported {
            pages: vec![oob_page],
        },
    )
    .unwrap();
    assert!(
        KvStorage::sync_tables_locked(&cache, &host, None).is_err(),
        "out-of-bounds page must be refused by sync_tables_locked"
    );
}

/// Dual-arena (`WriteProtection::Always`) E4M3 layouts align `mut_va_start` so `4 * mut_index_base`
/// lands on an exact VMM granularity boundary (isolating shared `ImmutableArena` scale segments
/// from epoch-private `MutableArena` scale segments), refuse guard-gap/misaligned copies, and tag
/// `BlockCopy.class` for `Clone` and `Load`.
#[test]
fn dual_arena_e4m3_aligns_scale_boundary_and_validates_copies() {
    use proto::config::WriteProtection;
    use storage::runtime::{Completion, GroupId, OwnerId, Request, RequestId};
    use tensor::DType;

    let field = |name: &str| StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims: vec![2, 128],
    };
    let kv = ContextLayout::appended_planes("kv", (0, 0), 2, vec![field("keys"), field("values")]);
    // Non-64 block size (32 tokens) stored in E4M3.
    let layout = std::sync::Arc::new(super::CacheLayout::new(&[kv], 32, DType::F8E4M3).unwrap());
    let app = layout.appended().next().unwrap().1;
    let unit = super::layout::MAX_ALIGN;
    let units = 4_u32;
    let config = super::KvCacheConfig {
        layout: std::sync::Arc::clone(&layout),
        units,
        unit_bytes: unit,
        slots: 2,
        width: 4,
        segments: None,
        step: StepCounts::default(),
        queue_depth: 2,
        write_protection: WriteProtection::Always,
    };
    let mut cache = KvStorage::meta(config).unwrap();
    cache
        .set_regions(super::CacheRegions {
            arena: 0,
            arena_ro: Some(1),
            host: vec![Some(2)],
        })
        .unwrap();

    let mut_base = cache.mutable_base_offset();
    let region_bytes = u64::from(units) * unit;
    assert!(mut_base >= region_bytes + unit);
    assert_eq!(mut_base % app.align, 0);
    let mut_index_base = (mut_base / app.align) as usize;
    assert_eq!(
        (4 * mut_index_base as u64) % unit,
        0,
        "4 * mut_index_base must land on an exact VMM granularity boundary"
    );

    let pp = cache.per_page_layout(0).unwrap();
    assert!(pp.is_dual());
    assert_eq!(pp.ro_pages, (region_bytes / app.align) as usize);
    assert_eq!(pp.mut_index_base, mut_index_base);
    assert_eq!(pp.rw_pages, pp.ro_pages);
    assert!(pp.check_range(0, 2, "ro").is_ok());
    assert!(pp.check_range(mut_index_base as u64, 2, "rw").is_ok());
    assert!(pp.check_range(pp.ro_pages as u64, 1, "guard").is_err());

    let block_bytes = app.block_bytes();
    let host_bytes = layout.classes[0].host_bytes();
    assert!(host_bytes > block_bytes);

    // Valid intra-arena D2D clone (`kv_ro -> kv_rw` and `kv_rw -> kv_rw`).
    let ro_blk = Page {
        arena: 1,
        offset: 0,
        bytes: block_bytes,
    };
    let rw_blk_a = Page {
        arena: 0,
        offset: 0,
        bytes: block_bytes,
    };
    let rw_blk_b = Page {
        arena: 0,
        offset: block_bytes,
        bytes: block_bytes,
    };
    cache
        .copy_classified(
            &[(ro_blk, rw_blk_a, Some(0)), (rw_blk_a, rw_blk_b, Some(0))],
            None,
            None,
        )
        .unwrap();

    // Valid host<->device E4M3 Store and Load pass size/alignment/range checks and reach the host
    // tier check (`Error::State` in a meta arena without a mapped host tier).
    let host_blk = Page {
        arena: 2,
        offset: 0,
        bytes: host_bytes,
    };
    assert!(matches!(
        cache.copy(&[(rw_blk_a, host_blk), (host_blk, rw_blk_b)], None, None),
        Err(crate::error::Error::State(_))
    ));

    // Misaligned device offset for scaled host<->device copy must be refused explicitly as
    // `Error::Invalid` before reaching the host tier.
    let misaligned_dev = Page {
        arena: 0,
        offset: 256,
        bytes: block_bytes,
    };
    assert!(
        matches!(
            cache.copy(&[(host_blk, misaligned_dev)], None, None),
            Err(crate::error::Error::Invalid(_))
        ),
        "misaligned scaled block must be refused instead of truncating scale index"
    );

    // Mismatched host unit byte length must be refused as `Error::Invalid`.
    let wrong_host = Page {
        arena: 2,
        offset: 0,
        bytes: block_bytes,
    };
    assert!(matches!(
        cache.copy(&[(host_blk, rw_blk_a)], None, None),
        Err(crate::error::Error::State(_))
    ));
    assert!(matches!(
        cache.copy(&[(wrong_host, rw_blk_a)], None, None),
        Err(crate::error::Error::Invalid(_))
    ));

    // `PageTable` tags `BlockCopy.class` for `Clone` and `Load`, and leaves `Store` as `None`.
    let mut host = PageTable::new(
        GroupId(0),
        &[(0, block_bytes), (1, block_bytes), (2, host_bytes)],
        &[1],
    )
    .with_immutable_regions(&[1]);
    host.map(
        1,
        RequestId(1),
        Some(&Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        }),
        &Completion::Attached { slot: 1 },
    )
    .unwrap();
    host.map(
        1,
        RequestId(2),
        Some(&Request::Clone {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: storage::Key([1; 32]),
        }),
        &Completion::Copy {
            group: GroupId(0),
            keys: vec![storage::Key([1; 32])],
            from: vec![ro_blk],
            to: vec![rw_blk_a],
            encodings: None,
            parts: Vec::new(),
        },
    )
    .unwrap();
    let clone_copy = host.start_copy(u64::MAX).expect("clone copy queued");
    assert_eq!(clone_copy.class, Some(0));

    host.map(
        1,
        RequestId(3),
        Some(&Request::Load {
            owner: OwnerId(1),
            class: 0,
            at: 1,
            keys: vec![storage::Key([2; 32])],
        }),
        &Completion::Copy {
            group: GroupId(0),
            keys: vec![storage::Key([2; 32])],
            from: vec![host_blk],
            to: vec![rw_blk_b],
            encodings: None,
            parts: Vec::new(),
        },
    )
    .unwrap();
    let load_copy = host.start_copy(u64::MAX).expect("load copy queued");
    assert_eq!(load_copy.class, Some(0));

    host.map(
        0,
        RequestId(4),
        Some(&Request::Store {
            group: GroupId(0),
            keys: vec![storage::Key([3; 32])],
            tier: storage::runtime::Medium::Host,
            reservation: None,
        }),
        &Completion::Copy {
            group: GroupId(0),
            keys: vec![storage::Key([3; 32])],
            from: vec![rw_blk_a],
            to: vec![host_blk],
            encodings: None,
            parts: Vec::new(),
        },
    )
    .unwrap();
    let store_copy = host.start_copy(u64::MAX).expect("store copy queued");
    assert_eq!(store_copy.class, None);
}

/// On GPU in `WriteProtection::Always` mode with E4M3 KV cache:
/// - Intra-arena `KvStorage::copy()` (`Request::Clone` COW, both `kv_rw -> kv_rw` and
///   `kv_ro -> kv_rw`) atomically copies KV data bytes, per-page `written` flags, and per-page
///   E4M3 K/V `scales` via `SmCopier`;
/// - `poison_arena` cleanly resets both `ImmutableArena` and `MutableArena` per-page regions
///   without touching the unmapped `Guard` hole.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn dual_arena_e4m3_clone_copies_written_and_scales_on_gpu() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use proto::config::WriteProtection;
        use tensor::DType;

        let device = platform::DeviceId(0);
        let stream = platform::Stream::with_least_priority(device).unwrap();
        let g = platform::DualMapping::granularity(background, device).unwrap() as u64;

        let field = |name: &str| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 128],
        };
        let kv =
            ContextLayout::appended_planes("kv", (0, 0), 2, vec![field("keys"), field("values")]);
        let layout =
            std::sync::Arc::new(super::CacheLayout::new(&[kv], 64, DType::F8E4M3).unwrap());
        let app = layout.appended().next().unwrap().1;
        let config = super::KvCacheConfig {
            layout: std::sync::Arc::clone(&layout),
            units: 4,
            unit_bytes: g,
            slots: 2,
            width: 4,
            segments: None,
            step: StepCounts::default(),
            queue_depth: 2,
            write_protection: WriteProtection::Always,
        };
        let mut cache = KvStorage::open_with_rw(
            background,
            config,
            (Some(2), None, None),
            (device, &[], 1),
            &crate::storage::exclusive::LocalStorage::default(),
            &stream,
        )
        .unwrap();
        cache
            .set_regions(super::CacheRegions {
                arena: 0,
                arena_ro: Some(1),
                host: vec![None],
            })
            .unwrap();

        let mut_base = cache.mutable_base_offset();
        let block_bytes = app.block_bytes();
        let align = app.align;

        let src_rw = Page {
            arena: 0,
            offset: 0,
            bytes: block_bytes,
        };
        let dst_rw = Page {
            arena: 0,
            offset: block_bytes,
            bytes: block_bytes,
        };
        let pat = vec![0x6Au8; block_bytes as usize];
        write_arena_bytes(background, &cache, mut_base + src_rw.offset, &pat, &stream);

        let src_idx = (mut_base + src_rw.offset) / align;
        let dst_idx = (mut_base + dst_rw.offset) / align;

        let blocks = cache.blocks(0).unwrap();
        let (_, written, k_scales) = blocks.field(0, "keys").unwrap();
        let (_, _, v_scales) = blocks.field(0, "values").unwrap();
        let w_op = ops::operand(&written).unwrap();
        let ks_op = ops::operand(k_scales.as_ref().unwrap()).unwrap();
        let vs_op = ops::operand(v_scales.as_ref().unwrap()).unwrap();

        for layer in 0..2u64 {
            let k_val = 2.25_f32 + layer as f32;
            let v_val = 3.75_f32 + layer as f32;
            fault_probe::write_u8(
                background,
                device,
                &stream,
                w_op.address() + src_idx + layer,
                1,
            )
            .unwrap();
            fault_probe::write_u32(
                background,
                device,
                &stream,
                ks_op.address() + (src_idx + layer) * 4,
                k_val.to_bits(),
            )
            .unwrap();
            fault_probe::write_u32(
                background,
                device,
                &stream,
                vs_op.address() + (src_idx + layer) * 4,
                v_val.to_bits(),
            )
            .unwrap();
        }

        // Intra-arena Clone copy (`kv_rw -> kv_rw`) must propagate bytes, `written`, and K/V scales.
        for event in cache
            .copy_classified(&[(src_rw, dst_rw, Some(0))], Some(&stream), None)
            .unwrap()
        {
            event.wait().unwrap();
        }
        assert_eq!(
            read_arena_bytes(
                background,
                &cache,
                mut_base + dst_rw.offset,
                block_bytes as usize,
                &stream,
            ),
            pat
        );
        let mut dst_w = [0_u8; 2];
        platform::copy_to_host(
            background,
            &mut dst_w,
            &w_op.lease().unwrap().slice(dst_idx, 2).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(dst_w, [1, 1]);

        let mut dst_ks = [0_u8; 8];
        let mut dst_vs = [0_u8; 8];
        platform::copy_to_host(
            background,
            &mut dst_ks,
            &ks_op.lease().unwrap().slice(dst_idx * 4, 8).unwrap(),
            &stream,
        )
        .unwrap();
        platform::copy_to_host(
            background,
            &mut dst_vs,
            &vs_op.lease().unwrap().slice(dst_idx * 4, 8).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(
            f32::from_le_bytes(dst_ks[0..4].try_into().unwrap()),
            2.25_f32
        );
        assert_eq!(
            f32::from_le_bytes(dst_ks[4..8].try_into().unwrap()),
            3.25_f32
        );
        assert_eq!(
            f32::from_le_bytes(dst_vs[0..4].try_into().unwrap()),
            3.75_f32
        );
        assert_eq!(
            f32::from_le_bytes(dst_vs[4..8].try_into().unwrap()),
            4.75_f32
        );

        // `poison_arena` resets both subregions cleanly across the segmented Guard gap.
        cache.poison_arena(&stream, 0x7FC0_0000, &[]).unwrap();
        stream.synchronize().unwrap();
        platform::copy_to_host(
            background,
            &mut dst_w,
            &w_op.lease().unwrap().slice(dst_idx, 2).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(dst_w, [0, 0]);
        platform::copy_to_host(
            background,
            &mut dst_ks,
            &ks_op.lease().unwrap().slice(dst_idx * 4, 8).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(
            f32::from_le_bytes(dst_ks[0..4].try_into().unwrap()),
            1.0_f32
        );
        assert_eq!(
            f32::from_le_bytes(dst_ks[4..8].try_into().unwrap()),
            1.0_f32
        );
    });
}

/// Child helper invoked by [`dual_arena_sync_traces_raw_page_offsets_under_live_device_ledger`]
/// with `HLSE_DEVICE_LEDGER=1` (pure CPU, zero GPU opened).
#[test]
#[ignore = "[hw:helper] child helper invoked by dual_arena_sync_traces_raw_page_offsets_under_live_device_ledger"]
fn dual_arena_sync_live_device_ledger_child() {
    if std::env::var("HLSE_TEST_DUAL_SYNC_LEDGER_CHILD").as_deref() != Ok("1") {
        return;
    }
    use proto::config::WriteProtection;
    use storage::runtime::Page;
    use tensor::DType;

    let stream_raw = 0x8888_0001usize;
    let field = |name: &str, dtype: DType, dims: Vec<usize>| StateField {
        name: name.to_owned(),
        dtype,
        dims,
    };
    let kv = ContextLayout::appended_planes(
        "kv",
        (0, 0),
        2,
        vec![
            field("keys", DType::BF16, vec![2, 128]),
            field("values", DType::BF16, vec![2, 128]),
        ],
    );
    let unit = super::layout::MAX_ALIGN;

    // 1. Homogeneous pure-attention dual arena (`clears_placed_pages() == false`):
    //    `prepare_sync_entries` must emit raw untranslated `(arena, 0)` in `trace_fills` (NOT
    //    `mut_va_start + 0`) for both `reset=true` placements and `imported=true` pages, and
    //    `TraceState` must record raw `(arena, 0)` so `trace_forward_pages` matches `trace_fills`.
    let pure_layout = std::sync::Arc::new(
        super::CacheLayout::new(std::slice::from_ref(&kv), 16, DType::BF16).unwrap(),
    );
    assert!(!pure_layout.clears_placed_pages());
    let app_block = pure_layout.appended().next().unwrap().1.block_bytes();
    let mut pure = KvStorage::meta(super::KvCacheConfig {
        layout: std::sync::Arc::clone(&pure_layout),
        units: 4,
        unit_bytes: unit,
        slots: 2,
        width: 4,
        segments: None,
        step: StepCounts::default(),
        queue_depth: 2,
        write_protection: WriteProtection::Always,
    })
    .unwrap();
    pure.set_regions(super::CacheRegions {
        arena: 9,
        arena_ro: Some(8),
        host: vec![None],
    })
    .unwrap();
    assert!(pure.mutable_base_offset() > 0);

    let rw_placed = Page {
        arena: 9,
        offset: 0,
        bytes: app_block,
    };
    let rw_imported = Page {
        arena: 9,
        offset: app_block,
        bytes: app_block,
    };
    let prepared_pure = pure
        .prepare_sync_entries(
            [
                super::tables::PendingEntry {
                    slot: 1,
                    class: 0,
                    position: 0,
                    pages: std::slice::from_ref(&rw_placed),
                    writable: true,
                    reset: true,
                    imported: false,
                },
                super::tables::PendingEntry {
                    slot: 1,
                    class: 0,
                    position: 1,
                    pages: std::slice::from_ref(&rw_imported),
                    writable: false,
                    reset: false,
                    imported: true,
                },
            ],
            false,
        )
        .expect("pure dual-arena prepare_sync_entries succeeds");

    assert!(
        prepared_pure.trace_places.is_empty(),
        "homogeneous pure-attention arena does not emit Place"
    );
    assert_eq!(prepared_pure.trace_fills.len(), 2);
    assert_eq!(
        prepared_pure.trace_fills[0].range,
        pure.traced_arena(&rw_placed),
        "placed page fill must use raw untranslated offset 0, not mut_va_start"
    );
    assert_eq!(
        prepared_pure.trace_fills[1].range,
        pure.traced_arena(&rw_imported),
        "imported page fill must use raw untranslated offset"
    );

    // Feed fills + subsequent forward partial write & read through live `DeviceLedger` (0 refusals).
    platform::trace::try_issue_batch(stream_raw, &prepared_pure.trace_fills)
        .expect("fills accepted by live DeviceLedger");
    platform::trace::try_issue_batch(
        stream_raw,
        &[
            platform::trace::IssueOp {
                range: pure.traced_arena(&rw_placed),
                write: true,
                fill: false,
                moved: false,
                lease: 0,
            },
            platform::trace::IssueOp {
                range: pure.traced_arena(&rw_placed),
                write: false,
                fill: false,
                moved: false,
                lease: 0,
            },
            platform::trace::IssueOp {
                range: pure.traced_arena(&rw_imported),
                write: false,
                fill: false,
                moved: false,
                lease: 0,
            },
        ],
    )
    .expect("forward reads of placed and imported dual-arena pages must pass live DeviceLedger");

    // Verify `TraceState` stored untranslated `raw_page` (`offset = 0`, not `mut_va_start`).
    let pending = pure
        .trace
        .take_pending_reads(1, 0)
        .expect("pending reads recorded");
    assert_eq!(pending, vec![rw_placed, rw_imported]);
    let writable = pure
        .trace
        .writable_blocks(1, 0)
        .expect("writable blocks recorded");
    assert_eq!(writable.get(&0), Some(&vec![rw_placed]));

    // 2. Hybrid dual arena (`clears_placed_pages() == true`: attention + overwritten):
    //    Verify `Overwritten` placement emits `trace_fills` with raw offset AND `TraceState`
    //    records raw offset `0` for `Appended` pages in `MutableArena`.
    let gdn = ContextLayout::overwritten(
        "gdn",
        0,
        vec![vec![field("recurrent", DType::F32, vec![4, 16, 16])]],
    );
    let hybrid_layout =
        std::sync::Arc::new(super::CacheLayout::new(&[kv, gdn], 16, DType::BF16).unwrap());
    assert!(hybrid_layout.clears_placed_pages());
    let gdn_block = hybrid_layout.overwritten().next().unwrap().1.bytes;
    let mut hybrid = KvStorage::meta(super::KvCacheConfig {
        layout: std::sync::Arc::clone(&hybrid_layout),
        units: 4,
        unit_bytes: unit,
        slots: 2,
        width: 4,
        segments: None,
        step: StepCounts { pages: 4 },
        queue_depth: 2,
        write_protection: WriteProtection::Always,
    })
    .unwrap();
    hybrid
        .set_regions(super::CacheRegions {
            arena: 6,
            arena_ro: Some(5),
            host: vec![None, None],
        })
        .unwrap();
    assert!(hybrid.mutable_base_offset() > 0);

    let gdn_page = Page {
        arena: 6,
        offset: 0,
        bytes: gdn_block,
    };
    let prepared_gdn = hybrid
        .prepare_sync_entries(
            [super::tables::PendingEntry {
                slot: 1,
                class: 1,
                position: 0,
                pages: std::slice::from_ref(&gdn_page),
                writable: true,
                reset: true,
                imported: false,
            }],
            false,
        )
        .expect("hybrid overwritten prepare_sync_entries succeeds");
    assert_eq!(prepared_gdn.trace_fills.len(), 1);
    assert_eq!(
        prepared_gdn.trace_fills[0].range,
        hybrid.traced_arena(&gdn_page)
    );
    platform::trace::try_issue_batch(stream_raw, &prepared_gdn.trace_fills)
        .expect("overwritten page fill accepted by live DeviceLedger");
    platform::trace::try_issue(
        stream_raw,
        hybrid.traced_arena(&gdn_page),
        (false, false),
        false,
        0,
    )
    .expect("copy_states read of placed overwritten page must pass live DeviceLedger");

    // Verify `TraceState` and `trace_places`/`trace_fills` for hybrid `Appended` page in
    // `MutableArena` all use raw offset `0` (not `mut_va_start`), and pass live `DeviceLedger`.
    let hybrid_kv = Page {
        arena: 6,
        offset: 0,
        bytes: app_block,
    };
    let prepared_hybrid_kv = hybrid
        .prepare_sync_entries(
            [super::tables::PendingEntry {
                slot: 1,
                class: 0,
                position: 0,
                pages: std::slice::from_ref(&hybrid_kv),
                writable: true,
                reset: true,
                imported: false,
            }],
            false,
        )
        .expect("hybrid appended meta prepare succeeds");
    assert_eq!(
        prepared_hybrid_kv.trace_places,
        vec![hybrid.traced_arena(&hybrid_kv)],
        "hybrid appended trace_places must use raw offset 0, not mut_va_start"
    );
    assert_eq!(prepared_hybrid_kv.trace_fills.len(), 1);
    assert_eq!(
        prepared_hybrid_kv.trace_fills[0].range,
        hybrid.traced_arena(&hybrid_kv),
        "hybrid appended trace_fills must use raw offset 0, not mut_va_start"
    );
    platform::trace::try_place_batch(&prepared_hybrid_kv.trace_places)
        .expect("hybrid place accepted by live DeviceLedger");
    platform::trace::try_issue_batch(stream_raw, &prepared_hybrid_kv.trace_fills)
        .expect("hybrid fill accepted by live DeviceLedger");
    platform::trace::try_issue(
        stream_raw,
        hybrid.traced_arena(&hybrid_kv),
        (false, false),
        false,
        0,
    )
    .expect("hybrid forward read after clear must pass live DeviceLedger");
    let hybrid_pending = hybrid
        .trace
        .take_pending_reads(1, 0)
        .expect("hybrid pending reads recorded");
    assert_eq!(hybrid_pending, vec![hybrid_kv]);
}

#[test]
fn dual_arena_sync_traces_raw_page_offsets_under_live_device_ledger() {
    let exe = std::env::current_exe().expect("current test binary");
    let status = std::process::Command::new(exe)
        .args([
            "--exact",
            "storage::pool::tests::dual_arena_sync_live_device_ledger_child",
            "--ignored",
            "--nocapture",
        ])
        .env(platform::ledger::ENV, "1")
        .env("HLSE_TEST_DUAL_SYNC_LEDGER_CHILD", "1")
        .status()
        .expect("spawn dual_arena_sync live ledger child");
    assert!(
        status.success(),
        "dual_arena_sync_live_device_ledger_child failed: {status}"
    );
}
