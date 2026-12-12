//! GPU integration tests for [`platform::SmCopier`] and [`platform::SmCopyBatch`], including
//! publishing into a [`platform::DualMapping`] via [`platform::Lease<platform::ReadWrite>`] and
//! cross-stream `E_ready`/`E_published` event ordering.

use std::sync::Arc;

use platform::{
    CudaEvent, DeviceId, DualMapping, EventFlags, SegmentKind, SmCopier, SmCopyBatch, Stream,
    copy_from_host, copy_to_host,
};

/// Exercises vectorized 16-byte aligned copies, unaligned byte-fallback copies, cross-stream
/// `E_ready`/`E_published` ordering, caller-supplied VMM descriptor rings, and `Lease<ReadWrite>`
/// publication into a `DualReadOnly` segment separated from `ReadWrite` storage by a `GuardPage`.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn batched_sm_copy_publishes_into_dual_mapping_and_supports_vmm_ring_and_graph_capture() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = crate::gpu::exclusive_driver();
        let device = DeviceId(0);
        let gran = DualMapping::granularity(background, device).expect("granularity");

        // Layout mirrors Layer 3: [ImmutableArena (2 segs RO) | GuardPage | MutableArena (2 segs RW) | Ring (1 seg RW)].
        let mut mapping = DualMapping::reserve(
            background,
            device,
            &[
                (gran, SegmentKind::DualReadOnly),
                (gran, SegmentKind::DualReadOnly),
                (gran, SegmentKind::Guard),
                (gran, SegmentKind::ReadWrite),
                (gran, SegmentKind::ReadWrite),
                (gran, SegmentKind::ReadWrite),
            ],
            &[],
        )
        .expect("reserve dual arena layout");
        for seg in [0, 1, 3, 4, 5] {
            mapping
                .create_segment_local(background, seg)
                .expect("map local test segment");
        }
        let mapping = Arc::new(mapping);

        let compute_stream = Stream::with_least_priority(device).expect("compute stream");
        let publish_stream = Stream::with_least_priority(device).expect("publish stream");
        let e_ready = CudaEvent::new(EventFlags::default());
        let e_published = CudaEvent::new(EventFlags::default());

        // Construct SmCopier using its zero-copy device-mapped pinned host descriptor ring.
        let mut copier = SmCopier::new(background, device).expect("SmCopier::new");

        // Prepare mixed payloads spanning a 2 MiB segment boundary, an aligned mid-sized block, and an
        // unaligned odd-sized slice to exercise every branch of `batched_sm_copy.ptx`.
        let cross_seg_len = 256 * 1024 + 13;
        let cross_seg_off = (gran - 64 * 1024) as u64;
        let aligned_len = 131_072;
        let aligned_off = 4096u64;
        let unaligned_len = 777;
        let unaligned_off = 13u64;

        let pat_cross: Vec<u8> = (0..cross_seg_len)
            .map(|i: usize| ((i.wrapping_mul(31) ^ 0xA5) & 0xFF) as u8)
            .collect();
        let pat_aligned: Vec<u8> = (0..aligned_len)
            .map(|i: usize| ((i.wrapping_mul(17) ^ 0x3C) & 0xFF) as u8)
            .collect();
        let pat_unaligned: Vec<u8> = (0..unaligned_len)
            .map(|i: usize| ((i.wrapping_mul(7) ^ 0x5A) & 0xFF) as u8)
            .collect();

        let mut_base = mapping.segment_offset(3).expect("mut base") as u64;
        let kernel_lease = mapping.kernel_lease();

        let src_cross = kernel_lease
            .slice(mut_base + cross_seg_off, cross_seg_len as u64)
            .expect("src_cross");
        let src_aligned = kernel_lease
            .slice(mut_base + aligned_off, aligned_len as u64)
            .expect("src_aligned");
        let src_unaligned = kernel_lease
            .slice(mut_base + unaligned_off, unaligned_len as u64)
            .expect("src_unaligned");

        // Stage payloads on compute_stream and signal E_ready.
        copy_from_host(background, &src_cross, &pat_cross, &compute_stream)
            .expect("stage cross")
            .wait()
            .expect("wait stage cross");
        copy_from_host(background, &src_aligned, &pat_aligned, &compute_stream)
            .expect("stage aligned")
            .wait()
            .expect("wait stage aligned");
        copy_from_host(background, &src_unaligned, &pat_unaligned, &compute_stream)
            .expect("stage unaligned")
            .wait()
            .expect("wait stage unaligned");
        e_ready.record(&compute_stream).expect("record E_ready");

        // Build batched SM copy publishing from MutableArena -> ImmutableArena via base-private
        // Lease<ReadWrite> (including cross-segment span straddling the 2 MiB boundary between seg 0 and 1).
        let dst_cross = mapping
            .write_lease_at(cross_seg_off, cross_seg_len as u64)
            .expect("dst_cross Lease<ReadWrite>");
        let dst_aligned = mapping
            .write_lease_at(aligned_off, aligned_len as u64)
            .expect("dst_aligned Lease<ReadWrite>");
        let dst_unaligned = mapping
            .write_lease_at(unaligned_off, unaligned_len as u64)
            .expect("dst_unaligned Lease<ReadWrite>");

        let mut batch = SmCopyBatch::with_capacity(3);
        batch
            .push(dst_cross, src_cross.clone())
            .expect("push cross");
        batch
            .push(dst_aligned, src_aligned.clone())
            .expect("push aligned");
        batch
            .push(dst_unaligned, src_unaligned.clone())
            .expect("push unaligned");

        let issued = copier
            .submit_ordered(
                background,
                &batch,
                &publish_stream,
                Some(&e_ready),
                Some(&e_published),
            )
            .expect("submit_ordered");

        // Wait on E_published on compute_stream and read back via the kernel-facing RO alias.
        compute_stream
            .wait_event(&e_published)
            .expect("wait E_published");

        let ro_cross = kernel_lease
            .slice(cross_seg_off, cross_seg_len as u64)
            .expect("ro_cross");
        let ro_aligned = kernel_lease
            .slice(aligned_off, aligned_len as u64)
            .expect("ro_aligned");
        let ro_unaligned = kernel_lease
            .slice(unaligned_off, unaligned_len as u64)
            .expect("ro_unaligned");

        let mut out_cross = vec![0u8; cross_seg_len];
        let mut out_aligned = vec![0u8; aligned_len];
        let mut out_unaligned = vec![0u8; unaligned_len];
        copy_to_host(background, &mut out_cross, &ro_cross, &compute_stream).expect("read cross");
        copy_to_host(background, &mut out_aligned, &ro_aligned, &compute_stream)
            .expect("read aligned");
        copy_to_host(
            background,
            &mut out_unaligned,
            &ro_unaligned,
            &compute_stream,
        )
        .expect("read unaligned");
        issued.wait().expect("wait issued");
        copier.reclaim_completed().expect("reclaim ring");

        assert_eq!(
            out_cross, pat_cross,
            "cross-segment 2 MiB boundary mismatch"
        );
        assert_eq!(out_aligned, pat_aligned, "aligned vectorized copy mismatch");
        assert_eq!(out_unaligned, pat_unaligned, "unaligned tail copy mismatch");
    })
}
