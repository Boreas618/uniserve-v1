//! Deterministic F32 sample data shared by `matmul_tests` and `tensor_tests`.

use tensor::{Device, Result, Shape, Tensor};

/// A tensor of F32 values in `[-1, 1)` that depend on `seed` only, for tests whose expected
/// values are computed from their inputs.
pub(crate) fn sample<S: Into<Shape>>(seed: u64, shape: S, device: &Device) -> Result<Tensor> {
    let shape = shape.into();

    // SplitMix64: consecutive states are well mixed whatever the seed.
    let mut state = seed;
    let values = (0..shape.elem_count())
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;

            // The top 24 bits are exact in an f32.
            (z >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect::<Vec<_>>();

    Tensor::from_vec(values, shape, device)
}
