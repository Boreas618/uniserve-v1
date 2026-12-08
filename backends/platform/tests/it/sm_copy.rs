//! GPU integration tests for [`platform::SmCopier`] and [`platform::SmCopyBatch`], including
//! publishing into a [`platform::DualMapping`] via [`platform::Lease<platform::ReadWrite>`],
//! cross-stream `E_ready`/`E_published` event ordering, caller-supplied VMM descriptor rings, and
//! static CUDA graph capture.

use std::sync::Arc;

use platform::{
    Capture, CaptureMode, CudaEvent, DeviceAllocation, DeviceId, DualMapping, EventFlags, Graph,
    SegmentKind, SmCopier, SmCopyBatch, SmCopyDesc, Stream, copy_from_host, copy_to_host,
};

/// Exercises vectorized 16-byte aligned copies, unaligned byte-fallback copies, cross-stream
/// `E_ready`/`E_published` ordering, caller-supplied VMM descriptor rings, and `Lease<ReadWrite>`
/// publication into a `DualReadOnly` segment separated from `ReadWrite` storage by a `GuardPage`.
#[test]
#[ignore = "requires a CUDA device"]
fn batched_sm_copy_publishes_into_dual_mapping_and_supports_vmm_ring_and_graph_capture() {
    let _driver = crate::gpu::exclusive_driver();
    let device = DeviceId(0);
    let gran = DualMapping::granularity(device).expect("granularity");

    // Layout mirrors Layer 3: [ImmutableArena (2 segs RO) | GuardPage | MutableArena (2 segs RW) | Ring (1 seg RW)].
    let mut mapping = DualMapping::reserve(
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
            .create_segment_local(seg)
            .expect("map local test segment");
    }
    let mapping = Arc::new(mapping);

    let compute_stream = Stream::with_least_priority(device).expect("compute stream");
    let publish_stream = Stream::with_least_priority(device).expect("publish stream");
    let e_ready = CudaEvent::new(EventFlags::default());
    let e_published = CudaEvent::new(EventFlags::default());

    // Construct SmCopier using the VMM-backed segment 5 as its device descriptor ring (zero
    // `cuMemAlloc_v2` / DeviceAllocation::linear).
    let ring_lease = mapping
        .segment_ro_lease(5)
        .expect("ring segment lease")
        .slice(0, 64 << 10)
        .expect("slice ring");
    let mut copier =
        SmCopier::with_device_ring(device, ring_lease).expect("SmCopier::with_device_ring");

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
    copy_from_host(&src_cross, &pat_cross, &compute_stream)
        .expect("stage cross")
        .wait()
        .expect("wait stage cross");
    copy_from_host(&src_aligned, &pat_aligned, &compute_stream)
        .expect("stage aligned")
        .wait()
        .expect("wait stage aligned");
    copy_from_host(&src_unaligned, &pat_unaligned, &compute_stream)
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
        .submit_ordered(&batch, &publish_stream, Some(&e_ready), Some(&e_published))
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
    copy_to_host(&mut out_cross, &ro_cross, &compute_stream).expect("read cross");
    copy_to_host(&mut out_aligned, &ro_aligned, &compute_stream).expect("read aligned");
    copy_to_host(&mut out_unaligned, &ro_unaligned, &compute_stream).expect("read unaligned");
    issued.wait().expect("wait issued");
    copier.reclaim_completed().expect("reclaim ring");

    assert_eq!(
        out_cross, pat_cross,
        "cross-segment 2 MiB boundary mismatch"
    );
    assert_eq!(out_aligned, pat_aligned, "aligned vectorized copy mismatch");
    assert_eq!(out_unaligned, pat_unaligned, "unaligned tail copy mismatch");

    // Static CUDA graph compatibility: capture `launch_descriptors` directly and replay.
    let graph_src = Arc::new(DeviceAllocation::linear(device, 4096).expect("graph_src"));
    let graph_dst = Arc::new(DeviceAllocation::linear(device, 4096).expect("graph_dst"));
    let desc_buf = Arc::new(
        DeviceAllocation::linear(device, std::mem::size_of::<SmCopyDesc>()).expect("desc_buf"),
    );
    let graph_pat: Vec<u8> = (0..4096).map(|i| ((i * 13 + 7) & 0xFF) as u8).collect();
    copy_from_host(&graph_src.lease(), &graph_pat, &compute_stream)
        .expect("stage graph_src")
        .wait()
        .expect("wait graph_src");
    let desc = SmCopyDesc {
        dst: graph_dst.address(),
        src: graph_src.address(),
        bytes: 4096,
    };
    // SAFETY: `SmCopyDesc` is `#[repr(C)]` plain data of 24 bytes.
    let desc_bytes = unsafe {
        std::slice::from_raw_parts(
            std::ptr::from_ref(&desc).cast::<u8>(),
            std::mem::size_of::<SmCopyDesc>(),
        )
    };
    copy_from_host(&desc_buf.lease(), desc_bytes, &compute_stream)
        .expect("stage desc")
        .wait()
        .expect("wait desc");

    let capture = Capture::begin(&compute_stream, CaptureMode::ThreadLocal).expect("begin capture");
    // SAFETY: `desc_buf`, `graph_src`, and `graph_dst` outlive the graph and replay below.
    unsafe {
        copier
            .launch_descriptors(&desc_buf.lease(), 1, &compute_stream)
            .expect("launch_descriptors in capture");
    }
    let graph: Graph = capture.end().expect("end capture");
    let exec = graph.instantiate().expect("instantiate graph");
    exec.launch(&compute_stream).expect("replay graph");
    let mut graph_out = vec![0u8; 4096];
    copy_to_host(&mut graph_out, &graph_dst.lease(), &compute_stream).expect("read graph_dst");
    assert_eq!(graph_out, graph_pat, "captured graph SM copy mismatch");
}
