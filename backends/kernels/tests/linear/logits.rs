//! The logits head's row moves on the device: the un-padding of a gathered sharded vocabulary
//! against the CPU's computation of the same function, and the gather of the rows a step samples
//! from against the rows it names. Both only move values, so they agree bit for bit.

#![cfg(test)]

use crate::support;

use nn::{DType, Tensor};
use ops::logits::{GatherArgs, LogitsGather, UnpadArgs, VocabUnpad};

fn vocab_unpad_cpu(gathered: &Tensor, vocabulary: usize, ranks: usize) -> Tensor {
    let (rows, padded) = gathered.dims2().unwrap();
    let width = padded / ranks;
    let held = vocabulary.div_ceil(ranks);
    let blocks = gathered.reshape((ranks, rows, width)).unwrap();
    let mut columns = Vec::with_capacity(ranks);
    for shard in 0..ranks {
        let first = (shard * held).min(vocabulary);
        let count = held.min(vocabulary - first);
        columns.push(blocks.get(shard).unwrap().narrow(1, 0, count).unwrap());
    }
    Tensor::cat(&columns, 1)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
}

/// `dims` values of a fixed pattern, as `dtype` on the CPU.
fn values(dims: &[usize], dtype: DType) -> Tensor {
    let count: usize = dims.iter().product();
    let data: Vec<f32> = (0..count)
        .map(|index| ((index as f32 * 0.37).sin()) * 8.0)
        .collect();
    Tensor::from_vec(data, dims, &nn::Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

/// An unsharded head and two and four shards whose last holds fewer ids, widened into FP32.
#[test]
fn vocab_unpad_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, vocabulary, ranks, padded) in [
        (3, 1000, 1, 1000),
        (4, 1001, 2, 1024),
        (2, 151_936, 4, 151_936),
    ] {
        let gathered = values(&[rows, padded], DType::BF16);
        let expected = vocab_unpad_cpu(&gathered, vocabulary as usize, ranks as usize);

        let gathered = bench.upload(&gathered);
        let out = bench.run(|| {
            let out = ops::empty((rows, vocabulary as usize), DType::F32)?;
            ops::call::<VocabUnpad>(UnpadArgs {
                gathered: ops::operand(&gathered)?,
                out: ops::operand(&out)?,
                ranks,
            })?;
            Ok(out)
        });
        let out = bench.download(&out);

        assert_eq!(
            support::max_difference(&out, &expected),
            0.0,
            "{rows} rows of {vocabulary} over {ranks} shards of {padded}"
        );
    }
}

#[test]
fn logits_gather_packs_the_named_rows() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (tokens, columns, dtype) in [(12, 2048, DType::BF16), (5, 100, DType::F32)] {
        let hidden = values(&[tokens, columns], dtype);
        let picked: Vec<i32> = vec![tokens as i32 - 1, 0, 3, 3];
        let rows = Tensor::from_vec(picked.clone(), picked.len(), &nn::Device::Cpu).unwrap();
        let index = Tensor::from_vec(
            picked.iter().map(|&row| row as u32).collect::<Vec<_>>(),
            picked.len(),
            &nn::Device::Cpu,
        )
        .unwrap();
        let expected = hidden.index_select(&index, 0).unwrap();

        let (hidden, rows) = (bench.upload(&hidden), bench.upload(&rows));
        let out = bench.run(|| {
            let out = ops::empty((picked.len(), columns), dtype)?;
            ops::call::<LogitsGather>(GatherArgs {
                hidden: ops::operand(&hidden)?,
                rows: ops::operand(&rows)?,
                out: ops::operand(&out)?,
            })?;
            Ok(out)
        });
        let out = bench.download(&out);

        assert_eq!(
            support::max_difference(&out, &expected),
            0.0,
            "{tokens}x{columns} {dtype:?}"
        );
    }
}
