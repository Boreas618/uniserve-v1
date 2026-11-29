//! V1 backend assumption device test:
//!
//! A write by a CUDA kernel into a read-only VMM mapping (`Protection::ReadOnly`) fails its
//! CUDA context with an illegal address error and leaves every physical byte untouched, while
//! another process importing the same physical allocation reads back the original bytes intact.
//! Also measures the per-block `cuMemSetAccess` (`protect_segment`) publish latency.

use std::ffi::c_void;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::process::Command;
use std::time::Instant;

use platform::{
    Device, HandleType, LaunchConfig, Library, PinnedBuffer, Protection, SegmentedMapping, Stream,
};

use crate::{at, locked};

use super::gpu::{DEVICE, exclusive_driver, read};

const KERNELS: &[u8] = include_bytes!("fixtures/kernels.ptx");

/// Child entry point invoked by [`writing_a_read_only_shared_block_faults_and_keeps_bytes`]:
/// imports the inherited POSIX VMM descriptor read-only, launches `write` against it, and asserts
/// the device context reports an illegal memory access without altering the shared bytes.
#[test]
#[ignore = "child helper invoked by writing_a_read_only_shared_block_faults_and_keeps_bytes"]
fn v1_fault_writer_child() {
    let Ok(raw_fd_str) = std::env::var("EVOSERVE_V1_FD") else {
        return;
    };
    let raw_fd: i32 = raw_fd_str.parse().expect("valid inherited fd");
    let bytes: usize = std::env::var("EVOSERVE_V1_BYTES")
        .expect("EVOSERVE_V1_BYTES")
        .parse()
        .expect("valid byte length");

    // SAFETY: the parent cleared FD_CLOEXEC on this duplicated descriptor exclusively for us.
    let descriptor = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    let device = Device::new(DEVICE).unwrap();
    let library = Library::load(&device, KERNELS).unwrap();
    let write = library.kernel("write").unwrap();
    let stream = Stream::new(DEVICE).unwrap();

    let mut mapping = SegmentedMapping::reserve(DEVICE, &[bytes], &[]).unwrap();
    mapping
        .import_protected(0, &descriptor, Protection::ReadOnly)
        .unwrap();

    let mut out = mapping.address();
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
    let msg = err.to_string();
    assert!(
        msg.contains("ILLEGAL_ADDRESS")
            || msg.contains("illegal")
            || msg.contains("700")
            || msg.contains("719"),
        "expected CUDA illegal memory access error on ReadOnly write, got: {msg}"
    );
    // Exit immediately so the poisoned CUDA primary context is torn down by the OS without
    // interfering with the parent process's healthy context.
    std::process::exit(0);
}

/// V1: publishing a block switches its VMM protection to `ReadOnly`
/// (`cuMemSetAccess`), a kernel writing to that mapping faults its context with an illegal
/// address, and the physical bytes stay bit-identical when read back in an unpoisoned context.
#[test]
#[ignore = "requires a CUDA device"]
fn writing_a_read_only_shared_block_faults_and_keeps_bytes() {
    let _driver = exclusive_driver();
    let granularity = HandleType::Descriptor.granularity(DEVICE).unwrap();
    let mut mapping = SegmentedMapping::reserve(DEVICE, &[granularity], &[]).unwrap();
    let descriptor = mapping.create(0).unwrap();
    let stream = Stream::new(DEVICE).unwrap();
    let host = PinnedBuffer::new(DEVICE, granularity).unwrap();

    // Initialize the block while writable (private).
    // SAFETY: segment 0 is mapped writable for `granularity` bytes and synchronized below.
    unsafe { platform::fill_u8(&at(mapping.address(), granularity), 0xA5, &stream).map(drop) }
        .unwrap();
    stream.synchronize().unwrap();

    // Measure `cuMemSetAccess` publish latency (ReadWrite -> ReadOnly -> ReadWrite -> ReadOnly).
    let rounds = 32usize;
    let mut protect_us = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        mapping.protect_segment(0, Protection::ReadWrite).unwrap();
        let t0 = Instant::now();
        mapping.protect_segment(0, Protection::ReadOnly).unwrap();
        protect_us.push(t0.elapsed().as_nanos() as f64 / 1_000.0);
    }
    protect_us.sort_by(f64::total_cmp);
    let median_us = protect_us[protect_us.len() / 2];
    let p95_us = protect_us[(protect_us.len() * 95) / 100];
    println!(
        "{{\"v1_protect_granularity_bytes\":{granularity},\"rounds\":{rounds},\"median_us\":{median_us:.3},\"p95_us\":{p95_us:.3}}}"
    );

    // Duplicate the VMM descriptor without FD_CLOEXEC so the child process inherits it.
    // SAFETY: `descriptor` is a valid open file descriptor; `dup` returns a fresh fd without
    // FD_CLOEXEC set.
    let child_fd = unsafe { libc::dup(descriptor.as_raw_fd()) };
    assert!(child_fd >= 0, "dup of VMM POSIX descriptor failed");
    // SAFETY: clearing FD_CLOEXEC on our freshly duplicated fd.
    let rc = unsafe { libc::fcntl(child_fd, libc::F_SETFD, 0) };
    assert_eq!(rc, 0, "clearing FD_CLOEXEC failed");

    let exe = std::env::current_exe().expect("current test binary path");
    let status = Command::new(exe)
        .args([
            "--exact",
            "v1_readonly::v1_fault_writer_child",
            "--ignored",
            "--nocapture",
        ])
        .env("EVOSERVE_V1_FD", child_fd.to_string())
        .env("EVOSERVE_V1_BYTES", granularity.to_string())
        .status()
        .expect("spawn V1 fault writer child");
    // SAFETY: parent closes its duplicated copy after child exits.
    unsafe { libc::close(child_fd) };
    assert!(
        status.success(),
        "V1 fault writer child did not observe the expected illegal-address fault: {status}"
    );

    // Verify every physical byte in the shared block is completely untouched in the parent's
    // unpoisoned context.
    // SAFETY: segment 0 remains mapped read-only and synchronized before reading `host`.
    unsafe {
        platform::copy(
            &locked(host.address(), granularity),
            &at(mapping.address(), granularity),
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
}
