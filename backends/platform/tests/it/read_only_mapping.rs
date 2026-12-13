//! The device test of the read-only mapping assumption (`tools/verification/README.md`):
//!
//! A write by a CUDA kernel into a read-only VMM mapping (`Protection::ReadOnly`) fails its
//! CUDA context with an illegal address error and leaves every physical byte untouched, while
//! another process importing the same physical allocation reads back the original bytes intact.

use std::ffi::c_void;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::process::Command;
use std::sync::Arc;

use platform::{
    Device, DeviceAllocation, DualMapping, HandleType, LaunchConfig, Library, PhysicalAllocation,
    PinnedBuffer, SegmentKind, Stream,
};

use crate::{at, locked};

use super::gpu::{DEVICE, exclusive_driver, read};
use platform::Background;

const KERNELS: &[u8] = include_bytes!("fixtures/kernels.ptx");

/// Payload segment index inside the 3-segment `[Guard, DualReadOnly, Guard]` test layout.
const GUARDED_PAYLOAD: usize = 1;

fn reserve_guarded(background: &Background, bytes: usize) -> DualMapping {
    let g = HandleType::Descriptor.granularity(DEVICE).unwrap();
    DualMapping::reserve(
        background,
        DEVICE,
        &[
            (g, SegmentKind::Guard),
            (bytes, SegmentKind::DualReadOnly),
            (g, SegmentKind::Guard),
        ],
        &[],
    )
    .unwrap()
}

/// Duplicates `descriptor` without `FD_CLOEXEC`, spawns the named ignored child test with the
/// inherited fd passed in `fd_env`, and closes the parent's duplicated fd afterward.
fn spawn_child_with_fd(
    test_name: &str,
    fd_env: &str,
    descriptor: &OwnedFd,
    extra_envs: &[(&str, &str)],
) -> std::process::ExitStatus {
    // SAFETY: `descriptor` is a valid open file descriptor; `dup` returns a fresh fd.
    let child_fd = unsafe { libc::dup(descriptor.as_raw_fd()) };
    assert!(child_fd >= 0, "dup of VMM POSIX descriptor failed");
    // SAFETY: clearing FD_CLOEXEC on our freshly duplicated fd for child inheritance.
    let rc = unsafe { libc::fcntl(child_fd, libc::F_SETFD, 0) };
    assert_eq!(rc, 0, "clearing FD_CLOEXEC failed");

    let exe = std::env::current_exe().expect("current test binary path");
    let mut cmd = Command::new(exe);
    cmd.args(["--exact", test_name, "--ignored", "--nocapture"])
        .env(fd_env, child_fd.to_string());
    for &(key, val) in extra_envs {
        cmd.env(key, val);
    }
    let status = cmd.status().expect("spawn child test process");
    // SAFETY: parent closes its duplicated copy after the child exits.
    unsafe { libc::close(child_fd) };
    status
}

/// Child entry point invoked by [`writing_a_read_only_shared_block_faults_and_keeps_bytes`]:
/// imports the inherited POSIX VMM descriptor read-only, launches `write` against it, and asserts
/// the device context reports an illegal memory access without altering the shared bytes.
#[test]
#[ignore = "[hw:helper] child helper invoked by writing_a_read_only_shared_block_faults_and_keeps_bytes"]
fn fault_writer_child() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let Ok(raw_fd_str) = std::env::var("HLSE_FAULT_WRITER_FD") else {
            return;
        };
        let raw_fd: i32 = raw_fd_str.parse().expect("valid inherited fd");
        let bytes: usize = std::env::var("HLSE_FAULT_WRITER_BYTES")
            .expect("HLSE_FAULT_WRITER_BYTES")
            .parse()
            .expect("valid byte length");

        // SAFETY: the parent cleared FD_CLOEXEC on this duplicated descriptor exclusively for us.
        let descriptor = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let device = Device::new(DEVICE).unwrap();
        let library = Library::load(background, &device, KERNELS).unwrap();
        let write = library.kernel("write").unwrap();
        let stream = Stream::with_least_priority(DEVICE).unwrap();

        let mut mapping = DualMapping::reserve(
            background,
            DEVICE,
            &[(bytes, SegmentKind::DualReadOnly)],
            &[],
        )
        .unwrap();
        mapping
            .import_segments(background, &[(0, &descriptor)])
            .unwrap();

        let mut out = mapping.kernel_address();
        let mut poison = 0xDEAD_BEEFu32;
        let mut parameters: [*mut c_void; 2] = [(&raw mut out).cast(), (&raw mut poison).cast()];
        // Launch may succeed asynchronously; synchronizing the stream must surface the illegal address.
        // SAFETY: `parameters` matches `write(u64, u32)`, locals outlive the call,
        // and `mapping` stays live until the synchronization below completes.
        let launch_res = unsafe {
            write.launch_ex(
                &stream,
                &LaunchConfig::new([1, 1, 1], [8, 1, 1]),
                &mut parameters,
            )
        };
        let sync_res = launch_res.and_then(|()| stream.synchronize());
        let err = sync_res.expect_err("writing a ReadOnly VMM mapping must fault the CUDA context");
        // CUDA_ERROR_ILLEGAL_ADDRESS (700), or CUDA_ERROR_LAUNCH_FAILED (719) when the fault is
        // reported as a failed launch.
        assert!(
            matches!(
                err,
                platform::Error::Driver {
                    code: 700 | 719,
                    ..
                }
            ),
            "expected CUDA illegal memory access error on ReadOnly write, got: {err}"
        );
        // Exit immediately so the poisoned CUDA primary context is torn down by the OS without
        // interfering with the parent process's healthy context.
        std::process::exit(0);
    })
}

/// Publishing a block switches its VMM protection to `ReadOnly`
/// (`cuMemSetAccess`), a kernel writing to that mapping faults its context with an illegal
/// address, and the physical bytes stay bit-identical when read back in an unpoisoned context.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn writing_a_read_only_shared_block_faults_and_keeps_bytes() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let granularity = HandleType::Descriptor.granularity(DEVICE).unwrap();
        let mut mapping = DualMapping::reserve(
            background,
            DEVICE,
            &[(granularity, SegmentKind::DualReadOnly)],
            &[],
        )
        .unwrap();
        let descriptor = mapping.create_segment(background, 0).unwrap();
        let mapping = Arc::new(mapping);
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, granularity).unwrap();

        // Initialize the block through its base-private writable alias while kernel VA stays ReadOnly.
        platform::fill_u8(&mapping.segment_write_lease(0).unwrap(), 0xA5, &stream)
            .unwrap()
            .wait()
            .unwrap();

        let bytes_str = granularity.to_string();
        let status = spawn_child_with_fd(
            "read_only_mapping::fault_writer_child",
            "HLSE_FAULT_WRITER_FD",
            &descriptor,
            &[("HLSE_FAULT_WRITER_BYTES", &bytes_str)],
        );
        assert!(
            status.success(),
            "the fault writer child did not observe the expected illegal-address fault: {status}"
        );

        // Verify every physical byte in the shared block is completely untouched in the parent's
        // unpoisoned context.
        // SAFETY: segment 0 remains mapped read-only and synchronized before reading `host`.
        unsafe {
            platform::copy(
                &locked(&host, 0, granularity),
                &mapping.segment_ro_lease(0).unwrap(),
                &stream,
            )
            .map(drop)
        }
        .unwrap();
        stream.synchronize().unwrap();
        let bytes = read(&host);
        assert!(
            bytes.iter().all(|&b| b == 0xA5),
            "shared ReadOnly block bytes were corrupted after faulting write!"
        );
    })
}

/// Child entry point invoked by [`same_process_dual_mapping_read_only_faults_and_keeps_bytes`]:
/// maps the same 2 MiB physical allocation twice inside one process (`rw` ReadWrite and `ro`
/// ReadOnly), verifies writes via `rw` are visible via `ro` even after `ro` is ReadOnly (and
/// tests both mapping orders), then writes via `ro` to check independent hardware fault and
/// context poisoning.
#[test]
#[ignore = "[hw:helper] child helper invoked by same_process_dual_mapping_read_only_faults_and_keeps_bytes"]
fn same_process_dual_mapping_child() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let Ok(raw_fd_str) = std::env::var("HLSE_DUAL_MAP_FD") else {
            return;
        };
        let raw_fd: i32 = raw_fd_str.parse().expect("valid inherited fd");
        let bytes: usize = std::env::var("HLSE_DUAL_MAP_BYTES")
            .expect("HLSE_DUAL_MAP_BYTES")
            .parse()
            .expect("valid byte length");
        let ro_first = std::env::var("HLSE_DUAL_MAP_ORDER").as_deref() == Ok("ro_first");

        // SAFETY: parent cleared FD_CLOEXEC on this duplicated descriptor exclusively for this child.
        let descriptor = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let device = Device::new(DEVICE).unwrap();
        let library = Library::load(background, &device, KERNELS).unwrap();
        let write = library.kernel("write").unwrap();
        let nothing = library.kernel("nothing").unwrap();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let probe_stream = Stream::with_least_priority(DEVICE).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, bytes).unwrap();

        let (mut rw, mut ro) = (
            DualMapping::reserve(background, DEVICE, &[(bytes, SegmentKind::ReadWrite)], &[])
                .unwrap(),
            DualMapping::reserve(
                background,
                DEVICE,
                &[(bytes, SegmentKind::DualReadOnly)],
                &[],
            )
            .unwrap(),
        );
        if ro_first {
            ro.import_segments(background, &[(0, &descriptor)]).unwrap();
            rw.import_segments(background, &[(0, &descriptor)]).unwrap();
        } else {
            rw.import_segments(background, &[(0, &descriptor)]).unwrap();
            ro.import_segments(background, &[(0, &descriptor)]).unwrap();
        }
        assert_ne!(
            rw.kernel_address(),
            ro.kernel_address(),
            "rw and ro must have distinct VAs"
        );

        // 1. Write known byte pattern 0x5A via rw and kernel-write 0x1357_2468 into the first 8 u32s
        //    via rw AFTER both mappings exist, then read back via ro.
        // SAFETY: both mappings cover `bytes` of the same physical allocation and synchronize below.
        unsafe { platform::fill_u8(&at(&rw, 0, bytes), 0x5A, &stream).map(drop) }.unwrap();
        let mut rw_addr = rw.kernel_address();
        let mut sentinel = 0x1357_2468_u32;
        let mut rw_params: [*mut c_void; 2] =
            [(&raw mut rw_addr).cast(), (&raw mut sentinel).cast()];
        // SAFETY: `rw_params` matches `write(u64, u32)` and `rw` is ReadWrite.
        unsafe {
            write
                .launch_ex(
                    &stream,
                    &LaunchConfig::new([1, 1, 1], [8, 1, 1]),
                    &mut rw_params,
                )
                .unwrap();
        }
        // SAFETY: `ro` is ReadOnly and `host` is pinned for `bytes`.
        unsafe {
            platform::copy(&locked(&host, 0, bytes), &at(&ro, 0, bytes), &stream)
                .map(drop)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let observed = read(&host);
        let expected_head = 0x1357_2468_u32.to_le_bytes();
        for i in 0..8 {
            assert_eq!(
                &observed[i * 4..(i + 1) * 4],
                &expected_head,
                "word {i} read via ro did not match kernel write via rw"
            );
        }
        assert!(
            observed[32..].iter().all(|&b| b == 0x5A),
            "tail bytes read via ro did not match fill_u8 via rw"
        );

        // 2. Launch kernel attempting to write 0xDEAD_BEEF via the ReadOnly alias `ro`.
        let mut ro_addr = ro.kernel_address();
        let mut poison = 0xDEAD_BEEF_u32;
        let mut ro_params: [*mut c_void; 2] = [(&raw mut ro_addr).cast(), (&raw mut poison).cast()];
        // SAFETY: `ro_params` matches `write(u64, u32)`; intentionally faults against ReadOnly VA.
        let launch_res = unsafe {
            write.launch_ex(
                &stream,
                &LaunchConfig::new([1, 1, 1], [8, 1, 1]),
                &mut ro_params,
            )
        };
        let sync_res = launch_res.and_then(|()| stream.synchronize());

        // 3. Confirm the CUDA primary context is poisoned after the hardware fault.
        let mut empty_params: [*mut c_void; 0] = [];
        // SAFETY: `nothing` takes no parameters.
        let poison_check = unsafe {
            nothing.launch_ex(
                &probe_stream,
                &LaunchConfig::new([1, 1, 1], [1, 1, 1]),
                &mut empty_params,
            )
        }
        .and_then(|()| probe_stream.synchronize());
        assert!(
            poison_check.is_err(),
            "expected poisoned context after illegal address fault"
        );

        let err =
            sync_res.expect_err("writing via ro alias in same-process DualMapping must fault");
        assert!(
            matches!(
                err,
                platform::Error::Driver {
                    code: 700 | 719,
                    ..
                }
            ),
            "expected CUDA_ERROR_ILLEGAL_ADDRESS (700) or LAUNCH_FAILED (719), got: {err}"
        );
        std::process::exit(0);
    })
}

/// Same-process DualMapping probe: maps one 2 MiB `PhysicalAllocation` simultaneously as
/// `Protection::ReadWrite` (`rw`) and `Protection::ReadOnly` (`ro`) inside the same process,
/// verifies both mapping orders (`rw_first` and `ro_first`), confirms writes through `rw` appear
/// through `ro`, confirms a kernel write through `ro` independently faults with
/// `CUDA_ERROR_ILLEGAL_ADDRESS` (700), and verifies in the parent's unpoisoned context that every
/// physical byte remains bit-identical.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn same_process_dual_mapping_read_only_faults_and_keeps_bytes() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let granularity = PhysicalAllocation::granularity(background, DEVICE).unwrap();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, granularity).unwrap();

        for order in ["rw_first", "ro_first"] {
            let (_phys, descriptor) =
                PhysicalAllocation::create(background, DEVICE, granularity).unwrap();
            let mut parent_ro = DualMapping::reserve(
                background,
                DEVICE,
                &[(granularity, SegmentKind::DualReadOnly)],
                &[],
            )
            .unwrap();
            parent_ro
                .import_segments(background, &[(0, &descriptor)])
                .unwrap();

            let bytes_str = granularity.to_string();
            let status = spawn_child_with_fd(
                "read_only_mapping::same_process_dual_mapping_child",
                "HLSE_DUAL_MAP_FD",
                &descriptor,
                &[
                    ("HLSE_DUAL_MAP_BYTES", &bytes_str),
                    ("HLSE_DUAL_MAP_ORDER", order),
                ],
            );
            assert!(
                status.success(),
                "same-process DualMapping child ({order}) failed: {status}"
            );

            // Verify in the parent's unpoisoned context that every physical byte is bit-identical to
            // what the child wrote via `rw` (first 8 u32s = 0x1357_2468, tail = 0x5A) with zero
            // corruption from the faulting `0xDEAD_BEEF` write via `ro`.
            // SAFETY: `parent_ro` and `host` cover `granularity` bytes and synchronize below.
            unsafe {
                platform::copy(
                    &locked(&host, 0, granularity),
                    &at(&parent_ro, 0, granularity),
                    &stream,
                )
                .map(drop)
                .unwrap();
            }
            stream.synchronize().unwrap();
            let bytes = read(&host);
            let expected_head = 0x1357_2468_u32.to_le_bytes();
            for i in 0..8 {
                assert_eq!(
                    &bytes[i * 4..(i + 1) * 4],
                    &expected_head,
                    "order={order}: parent word {i} corrupted after faulting ro write"
                );
            }
            assert!(
                bytes[32..].iter().all(|&b| b == 0x5A),
                "order={order}: parent tail bytes corrupted after faulting ro write"
            );
        }
    })
}

/// Child helper for [`dual_mapping_and_guard_page_enforce_hardware_isolation`]: imports a shared
/// descriptor into [`DualMapping::import_guarded`], writes via `Lease<ReadWrite>`, verifies
/// readback via `segment_ro_lease`, and then executes the requested fault case (`ro_write`,
/// `inline_lead_guard`, `inline_trail_guard`, `standalone_guard_read`, `standalone_guard_write`).
#[test]
#[ignore = "[hw:helper] child helper invoked by dual_mapping_and_guard_page_enforce_hardware_isolation"]
fn dual_mapping_guard_fault_child() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let Ok(case) = std::env::var("HLSE_DUAL_FAULT_CASE") else {
            return;
        };
        let bytes: usize = std::env::var("HLSE_DUAL_FAULT_BYTES")
            .expect("HLSE_DUAL_FAULT_BYTES")
            .parse()
            .expect("valid byte length");

        let device = Device::new(DEVICE).unwrap();
        let library = Library::load(background, &device, KERNELS).unwrap();
        let write = library.kernel("write").unwrap();
        let read_copy = library.kernel("read_copy").unwrap();
        let stream = Stream::with_least_priority(DEVICE).unwrap();

        let (fault_addr, is_read, _keep_dual, _keep_dst) = match case.as_str() {
            "ro_write" => {
                let raw_fd: i32 = std::env::var("HLSE_DUAL_FAULT_FD")
                    .expect("HLSE_DUAL_FAULT_FD")
                    .parse()
                    .expect("valid fd");
                // SAFETY: parent cleared FD_CLOEXEC on this duplicated descriptor for this child.
                let descriptor = unsafe { OwnedFd::from_raw_fd(raw_fd) };
                let mut dual = reserve_guarded(background, bytes);
                dual.import_segments(background, &[(GUARDED_PAYLOAD, &descriptor)])
                    .unwrap();
                let dual = Arc::new(dual);
                let rw = dual.segment_write_lease(GUARDED_PAYLOAD).unwrap();
                let ro = dual.segment_ro_lease(GUARDED_PAYLOAD).unwrap();

                // Write 0x3C via base-private Lease<ReadWrite> and verify readback via RO Lease.
                platform::fill_u8(&rw, 0x3C, &stream)
                    .unwrap()
                    .wait()
                    .unwrap();
                let head_words: [u32; 4] = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
                let head_bytes: Vec<u8> = head_words.iter().flat_map(|w| w.to_le_bytes()).collect();
                platform::copy_from_host(
                    background,
                    &rw.slice(0, 16).unwrap(),
                    &head_bytes,
                    &stream,
                )
                .unwrap()
                .wait()
                .unwrap();

                let mut host = vec![0u8; bytes];
                platform::copy_to_host(background, &mut host, &ro, &stream).unwrap();
                assert_eq!(&host[..16], &head_bytes[..]);
                assert!(host[16..].iter().all(|&b| b == 0x3C));

                let addr = ro.address();
                (addr, false, Some(dual), None)
            }
            "inline_lead_guard" => {
                let mut dual = reserve_guarded(background, bytes);
                dual.create_segment_local(background, GUARDED_PAYLOAD)
                    .unwrap();
                let dual = Arc::new(dual);
                let ro = dual.segment_ro_lease(GUARDED_PAYLOAD).unwrap();
                // 4 bytes before payload lies inside segment 0 (leading Guard hole).
                (ro.address() - 4, false, Some(dual), None)
            }
            "inline_trail_guard" => {
                let mut dual = reserve_guarded(background, bytes);
                dual.create_segment_local(background, GUARDED_PAYLOAD)
                    .unwrap();
                let dual = Arc::new(dual);
                let ro = dual.segment_ro_lease(GUARDED_PAYLOAD).unwrap();
                // Byte right after payload lies inside segment 2 (trailing Guard hole).
                (ro.address() + bytes as u64, false, Some(dual), None)
            }
            "standalone_guard_write" => {
                let guard = Arc::new(
                    DualMapping::reserve(background, DEVICE, &[(bytes, SegmentKind::Guard)], &[])
                        .unwrap(),
                );
                assert_eq!(guard.mapped_bytes(), 0);
                (guard.kernel_address(), false, Some(guard), None)
            }
            "standalone_guard_read" => {
                let guard = Arc::new(
                    DualMapping::reserve(background, DEVICE, &[(bytes, SegmentKind::Guard)], &[])
                        .unwrap(),
                );
                let dst = Arc::new(DeviceAllocation::linear(background, DEVICE, 64).unwrap());
                (guard.kernel_address(), true, Some(guard), Some(dst))
            }
            other => panic!("unexpected HLSE_DUAL_FAULT_CASE={other}"),
        };

        let sync_res = if is_read {
            let mut src = fault_addr;
            let mut dst = _keep_dst.as_ref().unwrap().address();
            let mut params: [*mut c_void; 2] = [(&raw mut src).cast(), (&raw mut dst).cast()];
            // SAFETY: `read_copy(u64, u64)` intentionally reads unmapped GuardPage VA.
            unsafe {
                read_copy.launch_ex(
                    &stream,
                    &LaunchConfig::new([1, 1, 1], [1, 1, 1]),
                    &mut params,
                )
            }
            .and_then(|()| stream.synchronize())
        } else {
            let mut out = fault_addr;
            let mut poison = 0xDEAD_BEEF_u32;
            let mut params: [*mut c_void; 2] = [(&raw mut out).cast(), (&raw mut poison).cast()];
            // SAFETY: `write(u64, u32)` intentionally writes RO or unmapped GuardPage VA.
            unsafe {
                write.launch_ex(
                    &stream,
                    &LaunchConfig::new([1, 1, 1], [1, 1, 1]),
                    &mut params,
                )
            }
            .and_then(|()| stream.synchronize())
        };

        let err = sync_res.expect_err(&format!("case {case} must trigger a hardware fault"));
        assert!(
            matches!(
                err,
                platform::Error::Driver {
                    code: 700 | 719,
                    ..
                }
            ),
            "case {case}: expected CUDA_ERROR_ILLEGAL_ADDRESS (700) or LAUNCH_FAILED (719), got: {err}"
        );
        std::process::exit(0);
    })
}

/// End-to-end GPU verification of Layer 2 [`DualMapping`], `Lease<ReadWrite>`, and [`GuardPage`]:
///
/// 1. `DualMapping::create_guarded` / `import_guarded`: writes via `Lease<ReadWrite>` are visible
///    via `segment_ro_lease`, kernel writes to `segment_ro_lease` fault (700) in an isolated child,
///    and every physical byte in the parent's unpoisoned context stays bit-identical.
/// 2. Inline guard pages (`ro - 4`, `ro + bytes`) and standalone `GuardPage` (both read and write)
///    all independently trigger `CUDA_ERROR_ILLEGAL_ADDRESS` (700).
/// 3. Contiguous multi-segment `DualMapping` (`[DualReadOnly, DualReadOnly, Guard, ReadWrite,
///    ReadWrite]`): verifies cross-segment `write_lease_at` and `move_segment` (`ReadWrite <->
///    DualReadOnly` preserving physical bytes and exact `mapped_bytes`).
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn dual_mapping_and_guard_page_enforce_hardware_isolation() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let g = DualMapping::granularity(background, DEVICE).unwrap();
        let stream = Stream::with_least_priority(DEVICE).unwrap();
        let exe = std::env::current_exe().expect("current test binary path");

        // 1. Single-handle guarded DualMapping + child RO fault + parent byte integrity.
        let mut dual = reserve_guarded(background, g);
        let descriptor = dual.create_segment(background, GUARDED_PAYLOAD).unwrap();
        let dual = Arc::new(dual);
        assert_eq!(dual.mapped_bytes(), g);

        let g_str = g.to_string();
        let status = spawn_child_with_fd(
            "read_only_mapping::dual_mapping_guard_fault_child",
            "HLSE_DUAL_FAULT_FD",
            &descriptor,
            &[
                ("HLSE_DUAL_FAULT_CASE", "ro_write"),
                ("HLSE_DUAL_FAULT_BYTES", &g_str),
            ],
        );
        assert!(status.success(), "ro_write child failed: {status}");

        let parent_ro = dual.segment_ro_lease(GUARDED_PAYLOAD).unwrap();
        let mut observed = vec![0u8; g];
        platform::copy_to_host(background, &mut observed, &parent_ro, &stream).unwrap();
        let head_words: [u32; 4] = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
        let head_bytes: Vec<u8> = head_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(&observed[..16], &head_bytes[..]);
        assert!(
            observed[16..].iter().all(|&b| b == 0x3C),
            "DualMapping bytes corrupted after faulting RO kernel write"
        );

        // 2. Inline leading/trailing GuardPage writes + standalone GuardPage read & write faults.
        for case in [
            "inline_lead_guard",
            "inline_trail_guard",
            "standalone_guard_write",
            "standalone_guard_read",
        ] {
            let status = Command::new(&exe)
                .args([
                    "--exact",
                    "read_only_mapping::dual_mapping_guard_fault_child",
                    "--ignored",
                    "--nocapture",
                ])
                .env("HLSE_DUAL_FAULT_CASE", case)
                .env("HLSE_DUAL_FAULT_BYTES", g.to_string())
                .status()
                .expect("spawn guard fault child");
            assert!(status.success(), "guard fault case {case} failed: {status}");
        }

        // 3. Multi-segment `[DualReadOnly, DualReadOnly, Guard, ReadWrite, ReadWrite]`:
        //    cross-segment `write_lease_at` and `move_segment`.
        let mut arena = DualMapping::reserve(
            background,
            DEVICE,
            &[
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::DualReadOnly),
                (g, SegmentKind::Guard),
                (g, SegmentKind::ReadWrite),
                (g, SegmentKind::ReadWrite),
            ],
            &[],
        )
        .unwrap();
        // Guard segment cannot be mapped.
        assert!(arena.create_segment_local(background, 2).is_err());
        arena.create_segment_local(background, 0).unwrap();
        arena.create_segment_local(background, 1).unwrap();
        arena.create_segment_local(background, 3).unwrap();
        arena.create_segment_local(background, 4).unwrap();
        assert_eq!(arena.mapped_bytes(), 4 * g);

        // Release seg 1, then migrate seg 4 -> seg 1 (`ReadWrite -> DualReadOnly`), preserving bytes.
        let arena = Arc::new(arena);
        let rw_cross = arena.write_lease_at((g - 4096) as u64, 8192).unwrap();
        let pattern: Vec<u8> = (0..8192).map(|i| (i % 251) as u8).collect();
        platform::copy_from_host(background, &rw_cross, &pattern, &stream)
            .unwrap()
            .wait()
            .unwrap();
        let mut back = vec![0u8; 8192];
        platform::copy_to_host(
            background,
            &mut back,
            &arena.kernel_lease().slice((g - 4096) as u64, 8192).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(back, pattern, "cross-segment write_lease_at mismatch");

        // Populate seg 4 (ReadWrite) with 0x7E before migrating it into seg 1 (DualReadOnly).
        let seg4_lease = arena.segment_ro_lease(4).unwrap();
        let completed = platform::fill_u8(&seg4_lease, 0x7E, &stream)
            .unwrap()
            .wait()
            .unwrap();
        let fence = platform::StreamFence::from_completed(DEVICE, &completed);
        drop(seg4_lease);
        drop(rw_cross);

        let mut arena = Arc::try_unwrap(arena)
            .ok()
            .expect("unique DualMapping owner");
        arena
            .release_segment(background, &fence, 1)
            .unwrap()
            .into_detached();
        assert_eq!(arena.mapped_bytes(), 3 * g);
        arena.move_segment(background, &fence, 4, 1).unwrap();
        assert_eq!(arena.mapped_bytes(), 3 * g);
        assert!(arena.is_mapped(1));
        assert!(!arena.is_mapped(4));

        let arena = Arc::new(arena);
        let mut migrated = vec![0u8; 4096];
        platform::copy_to_host(
            background,
            &mut migrated,
            &arena.segment_ro_lease(1).unwrap().slice(0, 4096).unwrap(),
            &stream,
        )
        .unwrap();
        assert!(
            migrated.iter().all(|&b| b == 0x7E),
            "move_segment did not preserve physical bytes across ReadWrite -> DualReadOnly"
        );
    })
}

/// Child helper invoked by [`device_checker_refuses_copy_to_read_only_alias_before_cuda_fault`]
/// with `HLSE_DEVICE_LEDGER=1`: writes via `segment_write_lease`, verifies readback through a
/// sub-slice of `segment_ro_lease`, then attempts `copy_from_host` into that read-only sub-slice
/// and confirms the live device checker refuses with `Rule::ReadOnly` before any CUDA fault so
/// the stream stays healthy and physical bytes stay untouched.
#[test]
#[ignore = "[hw:helper] child helper invoked by device_checker_refuses_copy_to_read_only_alias_before_cuda_fault"]
fn checker_refuses_read_only_copy_child() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let Ok(bytes_str) = std::env::var("HLSE_RO_CHECKER_BYTES") else {
            return;
        };
        let bytes: usize = bytes_str.parse().expect("valid byte length");
        let stream = Stream::with_least_priority(DEVICE).unwrap();

        let mut dual = reserve_guarded(background, bytes);
        dual.create_segment_local(background, GUARDED_PAYLOAD)
            .unwrap();
        let dual = Arc::new(dual);
        let rw = dual.segment_write_lease(GUARDED_PAYLOAD).unwrap();
        let ro = dual.segment_ro_lease(GUARDED_PAYLOAD).unwrap();
        let ro_sub = ro.slice(4096, 64).unwrap();

        platform::fill_u8(&rw, 0x42, &stream)
            .unwrap()
            .wait()
            .unwrap();
        let mut readback = vec![0u8; 64];
        platform::copy_to_host(background, &mut readback, &ro_sub, &stream).unwrap();
        assert!(readback.iter().all(|&b| b == 0x42));

        let poison = vec![0xFFu8; 64];
        let err = platform::copy_from_host(background, &ro_sub, &poison, &stream)
            .expect_err("copy_from_host into ReadOnly sub-slice must be refused by DeviceMonitor");
        assert!(
            matches!(
                err,
                platform::Error::Ledger(platform::ledger::DeviceRuleError {
                    op: "issue",
                    rule: platform::ledger::Rule::ReadOnly,
                })
            ),
            "expected Error::Ledger(issue, Rule::ReadOnly), got: {err}"
        );

        // The refusal happened before submitting to CUDA, so the context stays healthy and bytes
        // remain bit-identical.
        stream.synchronize().unwrap();
        let mut after = vec![0u8; 64];
        platform::copy_to_host(background, &mut after, &ro_sub, &stream).unwrap();
        assert!(after.iter().all(|&b| b == 0x42));
    })
}

/// Spawns [`checker_refuses_read_only_copy_child`] with `HLSE_DEVICE_LEDGER=1` to confirm the
/// live device checker resolves a `DualMapping` `ReadOnly` sub-slice through `AddressSpace` and
/// refuses platform-level writes with `Rule::ReadOnly` before any CUDA driver call.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn device_checker_refuses_copy_to_read_only_alias_before_cuda_fault() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let g = DualMapping::granularity(background, DEVICE).unwrap();
        let exe = std::env::current_exe().expect("current test binary path");
        let status = Command::new(&exe)
            .args([
                "--exact",
                "read_only_mapping::checker_refuses_read_only_copy_child",
                "--ignored",
                "--nocapture",
            ])
            .env(platform::ledger::ENV, "1")
            .env("HLSE_RO_CHECKER_BYTES", g.to_string())
            .status()
            .expect("spawn RO checker child");
        assert!(
            status.success(),
            "checker_refuses_read_only_copy_child failed: {status}"
        );
    })
}
