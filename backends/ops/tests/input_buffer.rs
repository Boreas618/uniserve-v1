//! The input buffer on a GPU: an eager forward's host values reach the device whole, also when
//! one of them, or all of them together, take more than the buffer holds.

#![cfg(test)]

use std::sync::Arc;

use ops::{Context, Generation};
use platform::{DeviceAllocation, DeviceId, PinnedBuffer, Stream};
use tensor::{Device, Tensor};

/// The device memory the context allocates its tensors in.
const REGION: usize = 1 << 24;

/// The page-locked input buffer: far less than the forward copies.
const BUFFER: usize = 4096;

/// A forward copies a value of ten times the input buffer, then one that fits beside it, then
/// one that fits only after another wait: each arrives on the device as it was on the host.
#[test]
fn an_eager_forward_copies_more_than_its_input_buffer_holds() {
    platform::background::run(platform::Admission::Immediate, |background| {
        if DeviceId::count().unwrap_or(0) < 1 {
            eprintln!("skipped: the input buffer's copies need a CUDA device");
            return;
        }
        let id = DeviceId(0);
        let stream = Stream::with_least_priority(id).unwrap();
        let region = Arc::new(DeviceAllocation::linear(background, id, REGION).unwrap());
        let buffer = Arc::new(PinnedBuffer::new(background, id, BUFFER).unwrap());
        let context = Context::new(
            0,
            stream.clone(),
            Arc::new(Generation::new(1)),
            region.lease(),
        );
        // SAFETY: the buffer outlives the context's forward, and only the context writes it.
        unsafe {
            context.set_input_buffer(buffer.as_ptr(), buffer.len() as u64, Some(buffer.lease()))
        }
        .unwrap();

        let large: Vec<f32> = (0..10 * BUFFER / 4)
            .map(|index| index as f32 * 0.5)
            .collect();
        let small: Vec<f32> = vec![7.0; 64];
        let middle: Vec<f32> = (0..BUFFER / 4 - 8).map(|index| -(index as f32)).collect();

        // Device-to-host readback (`to_device(&Device::Cpu)`) carves page-locked staging via
        // `platform::copy_to_host_reserved`; reserve the size of the largest readback (`large`).
        let staging = platform::reserve_pinned(background, id, 10 * BUFFER).unwrap();
        let _staging = staging.enter();

        let read = {
            let _guard = context.enter();
            let device = ops::cuda(0);
            let copied: Vec<Tensor> = [&large, &small, &middle]
                .into_iter()
                .map(|values| {
                    Tensor::from_slice(values, values.len(), &Device::Cpu)
                        .unwrap()
                        .to_device(&device)
                        .unwrap()
                })
                .collect();
            stream.synchronize().unwrap();
            copied
                .iter()
                .map(|tensor| {
                    tensor
                        .to_device(&Device::Cpu)
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                })
                .collect::<Vec<_>>()
        };

        assert_eq!(read, [large, small, middle]);
        assert!(context.input_peak() <= BUFFER as u64);
    })
}
