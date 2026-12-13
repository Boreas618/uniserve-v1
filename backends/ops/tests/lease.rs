//! A capture's leases on a GPU: the recording a capture makes keeps the memory its launches named
//! for as long as it exists, and a launch over memory no lease covers is refused while a capture
//! is in progress.

#![cfg(test)]

use std::sync::{Arc, Weak};

use ops::{Arguments, Context, CubinMetadata, Error, Generation, Operand};
use platform::Background;
use platform::{DeviceAllocation, DeviceId, Stream};
use tensor::backend::Recording;
use tensor::{DType, Device};

/// The bytes of the region the capturing context allocates in.
const REGION: usize = 1 << 20;

/// The metadata of a kernel `_kernel(x_ptr: *u8, n: i32)`, as Triton states a plain kernel's.
fn metadata() -> CubinMetadata {
    let record = serde_json::json!({
        "name": "_kernel",
        "num_warps": 4,
        "shared": 0,
        "num_ctas": 1,
        "launch_pdl": false,
        "launch_cooperative_grid": false,
        "signature": {"x_ptr": "*u8", "n": "i32"},
        "global_scratch_size": 0,
        "global_scratch_align": 1,
        "profile_scratch_size": 0,
        "profile_scratch_align": 1,
        "definitions": {"BLOCK": 1024, "PDL": false},
    });
    CubinMetadata::parse(record.to_string().as_bytes()).unwrap()
}

/// Captures `forward` on GPU 0 under a launching context over a region of its own, and returns
/// the recording with what `forward` returned; `None` when no GPU is visible.
fn captured<T>(
    background: &Background,
    forward: impl FnOnce() -> T,
) -> Option<(Box<dyn Recording>, T)> {
    if DeviceId::count().unwrap_or(0) < 1 {
        eprintln!("skipped: a capture needs a CUDA device");
        return None;
    }
    let stream = Stream::with_least_priority(DeviceId(0)).unwrap();
    let region = Arc::new(DeviceAllocation::linear(background, DeviceId(0), REGION).unwrap());
    let context = Context::new(0, stream, Arc::new(Generation::new(1)), region.lease());
    let _guard = context.enter();

    let mut forward = Some(forward);
    let mut output = None;
    let recording = ops::capture(background, &mut || {
        output = forward.take().map(|forward| forward());
        Ok(())
    })
    .unwrap();
    Some((recording, output.unwrap()))
}

/// A tensor over memory an owner lent, made and read as an operand during a capture, holds the
/// owner for the recording: once the owner's own handle and the tensor are gone, the memory lives
/// until the recording is dropped, and is freed then.
#[test]
fn a_recording_keeps_the_memory_its_capture_named() {
    platform::background::run(platform::Admission::Immediate, |background| {
        if DeviceId::count().unwrap_or(0) < 1 {
            eprintln!("skipped: a capture needs a CUDA device");
            return;
        }
        let owner = Arc::new(DeviceAllocation::linear(background, DeviceId(0), 4096).unwrap());
        let weak: Weak<DeviceAllocation> = Arc::downgrade(&owner);
        let lease = owner.lease();
        drop(owner);

        let Some((recording, ())) = captured(background, move || {
            let tensor = ops::retained(&lease, 1024_usize, DType::F32, &ops::cuda(0)).unwrap();
            ops::operand(&tensor).unwrap();
        }) else {
            return;
        };

        platform::reclaim::flush(background).unwrap();
        assert!(weak.upgrade().is_some(), "the recording holds the owner");

        // A recording never launched returns its leases at once.
        drop(recording);
        platform::reclaim::flush(background).unwrap();
        assert!(
            weak.upgrade().is_none(),
            "the owner went with the recording"
        );
    })
}

/// A launch's view of no lease at an address other than zero is refused while a capture is in
/// progress, and packed as before outside one; a view of no elements at address zero is taken.
#[test]
fn a_capture_refuses_a_view_no_lease_covers() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let unleased = Operand::meta(0x1000, DType::U8, &[16]);
        let unread = Operand::unread();
        let metadata = metadata();

        let pack = |view: &Operand| {
            let mut arguments = Arguments::new("lease");
            arguments.pointer("x_ptr", view).i32("n", 16);
            arguments.parameters(&metadata).map(drop)
        };
        let Some((_recording, (refused, taken))) =
            captured(background, || (pack(&unleased), pack(&unread)))
        else {
            return;
        };

        assert!(matches!(refused, Err(Error::Unleased { address: 0x1000 })));
        assert!(taken.is_ok());
        assert!(pack(&unleased).is_ok());
    })
}

/// A dropped recording returns its leases only once the device passed its last replay: with the
/// stream held behind the replay, the owner of the memory the capture named outlives the drop,
/// and goes once the stream is let go.
#[test]
fn a_dropped_recording_keeps_the_memory_until_its_last_replay_passed() {
    platform::background::run(platform::Admission::Immediate, |background| {
        if DeviceId::count().unwrap_or(0) < 1 {
            eprintln!("skipped: a capture needs a CUDA device");
            return;
        }
        let owner = Arc::new(DeviceAllocation::linear(background, DeviceId(0), 4096).unwrap());
        let weak: Weak<DeviceAllocation> = Arc::downgrade(&owner);
        let lease = owner.lease();
        drop(owner);

        let stream = Stream::with_least_priority(DeviceId(0)).unwrap();
        let region = Arc::new(DeviceAllocation::linear(background, DeviceId(0), REGION).unwrap());
        let context = Context::new(
            0,
            stream.clone(),
            Arc::new(Generation::new(1)),
            region.lease(),
        );
        let _guard = context.enter();
        let Device::Backend(backend) = ops::cuda(0) else {
            unreachable!("the CUDA device is a backend device");
        };
        let mut recording = ops::capture(background, &mut || {
            let tensor = ops::retained(&lease, 1024_usize, DType::F32, &ops::cuda(0))?;
            ops::operand(&tensor)?;
            Ok(())
        })
        .unwrap();
        drop(lease);
        ops::instantiate(background, &mut *recording).unwrap();
        backend.replay(&*recording).unwrap();

        // Host work behind the replay holds the stream; the recording is dropped meanwhile.
        let (release, gate) = std::sync::mpsc::channel::<()>();
        stream
            .launch_host_fn(move || {
                let _ = gate.recv();
            })
            .unwrap();
        drop(recording);
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(
            weak.upgrade().is_some(),
            "the owner went before the stream passed the replay"
        );

        release.send(()).unwrap();
        stream.synchronize().unwrap();
        platform::reclaim::flush(background).unwrap();
        assert!(
            weak.upgrade().is_none(),
            "the owner went with the recording"
        );
    })
}
