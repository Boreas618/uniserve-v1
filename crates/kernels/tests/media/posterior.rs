//! The posterior kernel on the device: the moments to the sample through its FP16 round trip, in
//! both physical layouts of the moments, against the chain written out.

// The checks unwrap; clippy's test detection needs the crate to say it is a test crate.
#![cfg(test)]

use crate::support;

use nn::{DType, Device, Tensor};
use ops::posterior::{Args, Posterior};

/// The chain of one element: the clamp, the exponential of half the log-variance, the sample,
/// rounded to FP16 and back.
fn sample(mean: f32, log_variance: f32, noise: f32) -> f32 {
    let log_variance = log_variance.clamp(ops::posterior::CLAMP_MIN, ops::posterior::CLAMP_MAX);
    let sample = mean + (0.5 * log_variance).exp() * noise;
    Tensor::new(&[sample], &Device::Cpu)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()[0]
}

#[test]
fn the_sample_of_either_layout_is_the_chain_written_out() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    // 1500 positions of 4 channels: more than one block. The moments are one buffer cut by an
    // offset, channels-last (`[positions, 2 · channels]`) or channel-major
    // (`[2 · channels, positions]`, read through a transposed view).
    let (positions, channels) = (1500, 4);
    let moments: Vec<f32> = (0..positions * 2 * channels)
        .map(|index| (index as f32 * 0.731).sin() * 40.0)
        .collect();
    let noise: Vec<f32> = (0..positions * channels)
        .map(|index| (index as f32 * 0.173).cos())
        .collect();

    for channel_major in [false, true] {
        let element = |position: usize, channel: usize| {
            if channel_major {
                moments[channel * positions + position]
            } else {
                moments[position * 2 * channels + channel]
            }
        };
        let expected: Vec<f32> = (0..positions * channels)
            .map(|index| {
                let (position, channel) = (index / channels, index % channels);
                sample(
                    element(position, channel),
                    element(position, channels + channel),
                    noise[index],
                )
            })
            .collect();

        let shape = if channel_major {
            (2 * channels, positions)
        } else {
            (positions, 2 * channels)
        };
        let host = Tensor::from_slice(&moments, shape, &Device::Cpu).unwrap();
        let moments = bench.upload(&host);
        let noise =
            bench.upload(&Tensor::from_slice(&noise, (positions, channels), &Device::Cpu).unwrap());
        let out = bench.run(|| {
            let moments = if channel_major {
                moments.t()?
            } else {
                moments.clone()
            };
            let out = ops::empty((positions, channels), DType::F32)?;
            ops::call::<Posterior>(Args {
                mean: ops::operand(&moments.narrow(1, 0, channels)?)?,
                log_variance: ops::operand(&moments.narrow(1, channels, channels)?)?,
                noise: ops::operand(&noise)?,
                out: ops::operand(&out)?,
            })?;
            Ok(out)
        });
        let got = bench
            .download(&out)
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        // The device's exponential is within an FP32 ulp of the host's, which the FP16 round trip
        // absorbs or moves by one FP16 unit.
        for (index, (got, expected)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (got - expected).abs() <= 2.0_f32.powi(-10) * expected.abs().max(2.0_f32.powi(-14)),
                "element {index}, channel-major {channel_major}: {got} against {expected}"
            );
        }
    }
}
