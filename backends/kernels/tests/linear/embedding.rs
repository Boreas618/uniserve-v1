//! `embedding`'s kernel on the device: each token's row of this rank's shard, and zeros for a token
//! another shard holds, bit for bit.

#![cfg(test)]

use crate::support;

use nn::{DType, Tensor};

#[test]
fn embedding_gathers_the_shards_rows() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, hidden, first, ids) in [
        (64, 2048, 0, DType::U32),
        (16, 100, 16, DType::I64),
        (32, 512, 32, DType::I32),
    ] {
        let data: Vec<f32> = (0..rows * hidden)
            .map(|index| ((index as f32 * 0.37).sin()) * 2.0)
            .collect();
        let weight = Tensor::from_vec(data, (rows, hidden), &nn::Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        // Ids inside the shard and on both sides of it.
        let ids_of: Vec<u32> = (0..37_u32)
            .map(|token| (token * 13) % (first + rows as u32 + 8))
            .collect();
        let tokens = Tensor::from_vec(ids_of.clone(), 37, &nn::Device::Cpu)
            .unwrap()
            .to_dtype(ids)
            .unwrap();
        // Each token's row of the shard, or zeros for an id the shard does not hold.
        let zero = Tensor::zeros((1, hidden), DType::BF16, &nn::Device::Cpu).unwrap();
        let picked: Vec<Tensor> = ids_of
            .iter()
            .map(|&id| match id.checked_sub(first) {
                Some(row) if (row as usize) < rows => weight.narrow(0, row as usize, 1).unwrap(),
                _ => zero.clone(),
            })
            .collect();
        let expected = Tensor::cat(&picked, 0).unwrap();

        let (tokens, weight) = (bench.upload(&tokens), bench.upload(&weight));
        let out = bench.run(|| nn::functional::embedding(&tokens, &weight, first));
        let out = bench.download(&out);

        assert_eq!(
            support::max_difference(&out, &expected),
            0.0,
            "{rows} rows of {hidden} from id {first}, {ids:?} ids"
        );
    }
}
