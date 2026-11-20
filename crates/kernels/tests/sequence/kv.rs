//! The paged KV cache's writes on the device: the dense scatter against the rows each slot names,
//! bit for bit in the cache's type, and the quantizing write against the page scale it derives
//! and the values its pages decode to.

#![cfg(test)]

use crate::support;

use nn::{DType, Tensor};
use ops::kv::{self, KvWrite, KvWriteScaled, ScaledWriteArgs};

/// The slot that names no page: a token that writes nothing.
const NO_SLOT: u32 = u32::MAX;

/// `dims` values of a fixed pattern of amplitude two, as `dtype` on the CPU.
fn values(dims: &[usize], phase: f32, dtype: DType) -> Tensor {
    let count: usize = dims.iter().product();
    let data: Vec<f32> = (0..count)
        .map(|index| ((index as f32 * 0.37 + phase).sin()) * 2.0)
        .collect();
    Tensor::from_vec(data, dims, &nn::Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

/// `dims` zeros of `dtype` on the CPU.
fn zeros(dims: &[usize], dtype: DType) -> Tensor {
    Tensor::zeros(dims, dtype, &nn::Device::Cpu).unwrap()
}

/// The slots of a step: tokens into pages out of order, one token that writes nothing.
fn slots(page: u32) -> Vec<u32> {
    vec![3 * page + 1, 0, NO_SLOT, page + page - 1, 3 * page]
}

/// The pages `slots` write.
fn written_pages(slots: &[u32], page: u32) -> Vec<usize> {
    let mut pages: Vec<usize> = slots
        .iter()
        .filter(|&&slot| slot != NO_SLOT)
        .map(|&slot| (slot / page) as usize)
        .collect();
    pages.sort_unstable();
    pages.dedup();
    pages
}

/// Keys and values into a cache of their own type and of another, every row where its slot names
/// it, the pages it reaches flagged and every other element untouched.
#[test]
fn kv_write_scatters_each_row_into_its_slot() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let (pages, page, heads, dim) = (5, 16, 4, 128);
    for (dtype, cache) in [
        (DType::BF16, DType::BF16),
        (DType::BF16, DType::F16),
        (DType::F32, DType::BF16),
    ] {
        let slots = slots(page as u32);
        let tokens = slots.len();
        let key = values(&[tokens, heads, dim], 0.0, dtype);
        let value = values(&[tokens, heads, dim], 1.0, dtype);

        // The cache after the write: each written token's row, rounded once into the cache's type.
        let mut expected_key = zeros(&[pages * page, heads, dim], cache);
        let mut expected_value = zeros(&[pages * page, heads, dim], cache);
        for (token, &slot) in slots.iter().enumerate() {
            if slot == NO_SLOT {
                continue;
            }
            let row =
                |tensor: &Tensor| tensor.narrow(0, token, 1).unwrap().to_dtype(cache).unwrap();
            expected_key = expected_key
                .slice_assign(
                    &[slot as usize..slot as usize + 1, 0..heads, 0..dim],
                    &row(&key),
                )
                .unwrap();
            expected_value = expected_value
                .slice_assign(
                    &[slot as usize..slot as usize + 1, 0..heads, 0..dim],
                    &row(&value),
                )
                .unwrap();
        }
        let flagged = written_pages(&slots, page as u32);

        let slot_tensor = Tensor::from_vec(slots.clone(), tokens, &nn::Device::Cpu).unwrap();
        let (key, value, slot_tensor) = (
            bench.upload(&key),
            bench.upload(&value),
            bench.upload(&slot_tensor),
        );
        let key_cache = bench.upload(&zeros(&[pages, page, heads, dim], cache));
        let value_cache = bench.upload(&zeros(&[pages, page, heads, dim], cache));
        let key_flags = bench.upload(&zeros(&[pages, 1, 1, 1], DType::U8));
        let value_flags = bench.upload(&zeros(&[pages, 1, 1, 1], DType::U8));
        bench.run(|| {
            Ok(ops::call::<KvWrite>(kv::Args {
                key: ops::operand(&key)?,
                value: ops::operand(&value)?,
                key_cache: ops::operand(&key_cache)?,
                value_cache: ops::operand(&value_cache)?,
                slots: ops::operand(&slot_tensor)?,
                key_initialized: ops::operand(&key_flags)?,
                value_initialized: ops::operand(&value_flags)?,
            })?)
        });

        let case = format!("{dtype:?} into {cache:?}");
        let flat = |tensor: &Tensor| {
            bench
                .download(tensor)
                .reshape((pages * page, heads, dim))
                .unwrap()
        };
        assert_eq!(
            support::max_difference(&flat(&key_cache), &expected_key),
            0.0,
            "{case}"
        );
        assert_eq!(
            support::max_difference(&flat(&value_cache), &expected_value),
            0.0,
            "{case}"
        );
        for flags in [&key_flags, &value_flags] {
            let flags: Vec<u8> = bench
                .download(flags)
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let raised: Vec<usize> = (0..pages).filter(|&page| flags[page] == 1).collect();
            assert_eq!(raised, flagged, "{case}");
        }
    }
}

/// Rows into E4M3 pages of no history: each page written takes the scale its rows' largest
/// magnitude asks for, `max |v| / 448`, and its rows decode to the values within E4M3's rounding.
#[test]
fn kv_write_scaled_derives_each_page_scale() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let (pages, page, heads, dim) = (5, 16, 2, 64);
    for dtype in [DType::BF16, DType::F32] {
        let slots = slots(page as u32);
        let tokens = slots.len();
        let source = values(&[tokens, heads * dim], 0.5, dtype);
        let flagged = written_pages(&slots, page as u32);

        let slot_tensor = Tensor::from_vec(slots.clone(), tokens, &nn::Device::Cpu).unwrap();
        let rows = bench.upload(&source);
        let slot_tensor = bench.upload(&slot_tensor);
        let cache = bench.upload(&zeros(&[pages, page, heads, dim], DType::F8E4M3));
        let scales = bench.upload(&zeros(&[pages, 1, 1, 1], DType::F32));
        let flags = bench.upload(&zeros(&[pages, 1, 1, 1], DType::U8));
        bench.run(|| {
            Ok(ops::call::<KvWriteScaled>(ScaledWriteArgs {
                source: ops::operand(&rows)?,
                slots: ops::operand(&slot_tensor)?,
                scales: ops::operand(&scales)?,
                cache: ops::operand(&cache)?,
                initialized: ops::operand(&flags)?,
            })?)
        });

        let decoded: Vec<f32> = bench
            .download(&cache)
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let scale: Vec<f32> = bench
            .download(&scales)
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let raised: Vec<u8> = bench
            .download(&flags)
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let source: Vec<f32> = source
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let width = heads * dim;

        for &written in &flagged {
            assert_eq!(raised[written], 1, "{dtype:?}: page {written} is flagged");
            let largest = slots
                .iter()
                .enumerate()
                .filter(|&(_, &slot)| slot != NO_SLOT && (slot / page as u32) as usize == written)
                .flat_map(|(token, _)| source[token * width..(token + 1) * width].iter())
                .fold(0.0_f32, |largest, value| largest.max(value.abs()));
            let derived = largest / 448.0;
            assert!(
                (scale[written] - derived).abs() <= derived * 2.0_f32.powi(-20),
                "{dtype:?}: page {written}'s scale {} for a largest magnitude {largest}",
                scale[written]
            );
        }
        for (token, &slot) in slots.iter().enumerate() {
            if slot == NO_SLOT {
                continue;
            }
            let page_scale = scale[(slot / page as u32) as usize];
            let stored = &decoded[slot as usize * width..(slot as usize + 1) * width];
            for (column, (&code, &value)) in stored.iter().zip(&source[token * width..]).enumerate()
            {
                // E4M3 keeps three mantissa bits: half a unit is 2^-4 of the value, and the
                // smallest normal step below it bounds the subnormal range.
                let decoded = code * page_scale;
                let tolerance = value.abs() * 2.0_f32.powi(-4) + page_scale * 2.0_f32.powi(-9);
                assert!(
                    (decoded - value).abs() <= tolerance,
                    "{dtype:?}: token {token} column {column} decodes to {decoded}, not {value}"
                );
            }
        }
    }
}
