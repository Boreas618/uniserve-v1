//! The attention kernels on the device, against the CPU's computation of the same functions.
//!
//! Each check runs one of `ops`'s attention operators on device tensors, which resolves its kernel
//! in the built-in registry, compiles the module it reaches and launches it, and compares the
//! result with the function on the CPU tensors it uploaded. The allowance is the output's own
//! rounding plus the FP32 reductions' (`tolerance`): two implementations of a convex combination
//! of values accumulated in FP32 differ by a few units of the output's last place.

#![cfg(test)]

use crate::support;

use nn::{DType, Device, Tensor};

/// Uniform values in `[-scale, scale)` from a fixed seed: a linear congruential sequence, so a
/// check's inputs are the same on every run.
fn values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1_u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// A CPU tensor of `dims` of [`values`], in `dtype`.
fn random(dims: &[usize], seed: u64, scale: f32, dtype: DType) -> Tensor {
    let count = dims.iter().product();
    Tensor::from_vec(values(count, seed, scale), dims, &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

/// A CPU `U32` vector.
fn column(entries: &[u32]) -> Tensor {
    Tensor::from_vec(entries.to_vec(), entries.len(), &Device::Cpu).unwrap()
}

/// The allowance between the device's and the CPU's result of one attention: the output's
/// rounding twice over the largest magnitude, and the FP32 reductions' few units, at least one
/// unit of the output's last place at 1.
fn tolerance(expected: &Tensor, dtype: DType) -> f32 {
    let largest = expected
        .to_dtype(DType::F32)
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
        .max(1.0);
    let unit = match dtype {
        DType::BF16 => 2.0_f32.powi(-8),
        DType::F16 => 2.0_f32.powi(-11),
        _ => 2.0_f32.powi(-20),
    };
    4.0 * unit * largest
}

/// Asserts the device's result is the CPU's within [`tolerance`], naming the case.
fn assert_close(case: &str, device: &Tensor, expected: &Tensor) {
    let difference = support::max_difference(device, expected);
    let allowed = tolerance(expected, expected.dtype());
    assert!(
        difference <= allowed,
        "{case}: max |device - cpu| = {difference} exceeds {allowed}"
    );
}

// ---- dense_attention --------------------------------------------------------------------------

/// Packed sequences of `queries` and `keys` rows each, their offsets, and the tensors.
struct Dense {
    query: Tensor,
    key: Tensor,
    value: Tensor,
    offsets: Option<(Tensor, Tensor)>,
}

impl Dense {
    fn new(
        queries: &[u32],
        keys: &[u32],
        (q_heads, kv_heads, head_dim): (usize, usize, usize),
        dtype: DType,
        packed: bool,
    ) -> Self {
        let offsets = |lengths: &[u32]| {
            let mut ends = vec![0_u32];
            for length in lengths {
                ends.push(ends.last().unwrap() + length);
            }
            ends
        };
        let (q_ends, k_ends) = (offsets(queries), offsets(keys));
        let (q_tokens, kv_tokens) = (
            *q_ends.last().unwrap() as usize,
            *k_ends.last().unwrap() as usize,
        );
        Self {
            query: random(&[q_tokens, q_heads, head_dim], 21, 1.0, dtype),
            key: random(&[kv_tokens, kv_heads, head_dim], 22, 1.0, dtype),
            value: random(&[kv_tokens, kv_heads, head_dim], 23, 1.0, dtype),
            offsets: packed.then(|| (column(&q_ends), column(&k_ends))),
        }
    }

    fn upload(&self, bench: &mut support::Bench) -> Self {
        Self {
            query: bench.upload(&self.query),
            key: bench.upload(&self.key),
            value: bench.upload(&self.value),
            offsets: self
                .offsets
                .as_ref()
                .map(|(q, k)| (bench.upload(q), bench.upload(k))),
        }
    }

    fn attend(&self, causal: bool, window: Option<u32>) -> nn::Result<Tensor> {
        let scale = (self.query.dims()[2] as f32).sqrt().recip();
        if matches!(self.query.device(), Device::Cpu) {
            let (q_tokens, heads, head_dim) = self.query.dims3()?;
            let (kv_tokens, kv_heads, _) = self.key.dims3()?;
            let group = heads / kv_heads;
            let q = self.query.to_dtype(DType::F32)?.to_vec3::<f32>()?;
            let k = self.key.to_dtype(DType::F32)?.to_vec3::<f32>()?;
            let v = self.value.to_dtype(DType::F32)?.to_vec3::<f32>()?;
            let (q_bounds, k_bounds) = match &self.offsets {
                Some((qo, ko)) => (qo.to_vec1::<u32>()?, ko.to_vec1::<u32>()?),
                None => (vec![0, q_tokens as u32], vec![0, kv_tokens as u32]),
            };
            let mut out = vec![0.0_f32; q_tokens * heads * head_dim];
            for seq in 0..q_bounds.len() - 1 {
                let (qs, qe) = (q_bounds[seq] as usize, q_bounds[seq + 1] as usize);
                let (ks, ke) = (k_bounds[seq] as usize, k_bounds[seq + 1] as usize);
                for (q_pos, q_row) in q[qs..qe].iter().enumerate() {
                    let qi = qs + q_pos;
                    let k_hi = if causal { (ks + q_pos + 1).min(ke) } else { ke };
                    let k_lo = match (causal, window) {
                        (true, Some(w)) => ks + q_pos.saturating_sub(w as usize),
                        _ => ks,
                    };
                    for (h, q_head) in q_row.iter().enumerate() {
                        let g = h / group;
                        let mut scores = Vec::with_capacity(k_hi.saturating_sub(k_lo));
                        let mut peak = f32::NEG_INFINITY;
                        for k_row in &k[k_lo..k_hi] {
                            let dot: f32 = q_head.iter().zip(&k_row[g]).map(|(a, b)| a * b).sum();
                            let s = dot * scale;
                            peak = peak.max(s);
                            scores.push(s);
                        }
                        if scores.is_empty() {
                            continue;
                        }
                        let mut total = 0.0_f32;
                        let mut acc = vec![0.0_f32; head_dim];
                        for (v_row, &s) in v[k_lo..k_hi].iter().zip(&scores) {
                            let w = (s - peak).exp();
                            total += w;
                            for (a, &val) in acc.iter_mut().zip(&v_row[g]) {
                                *a += w * val;
                            }
                        }
                        let dst = (qi * heads + h) * head_dim;
                        for (slot, a) in out[dst..dst + head_dim].iter_mut().zip(&acc) {
                            *slot = a / total;
                        }
                    }
                }
            }
            return Ok(
                Tensor::from_vec(out, (q_tokens, heads, head_dim), &Device::Cpu)?
                    .to_dtype(self.query.dtype())?,
            );
        }
        let out = ops::empty(self.query.shape(), self.query.dtype())?;
        ops::call::<ops::attention::DenseAttention>(ops::attention::DenseArgs {
            query: ops::operand(&self.query)?,
            key: ops::operand(&self.key)?,
            value: ops::operand(&self.value)?,
            cu_seq_lens_q: self
                .offsets
                .as_ref()
                .map(|(q, _)| ops::operand(q))
                .transpose()?,
            cu_seq_lens_k: self
                .offsets
                .as_ref()
                .map(|(_, k)| ops::operand(k))
                .transpose()?,
            out: ops::operand(&out)?,
            scale,
            window_left: window.map_or(-1, |w| w as i32),
            causal,
            longest: None,
        })?;
        Ok(out)
    }
}

fn check_dense(
    bench: &mut support::Bench,
    case: &str,
    dense: &Dense,
    causal: bool,
    window: Option<u32>,
) {
    let expected = dense.attend(causal, window).unwrap();
    let device = dense.upload(bench);
    let attended = bench.run(|| device.attend(causal, window));
    assert_close(case, &bench.download(&attended), &expected);
}

/// The FP32 module in each form it compiles (packed or one sequence, causal or dense) and with a
/// window, which the call carries: the audio encoder's heads, 8 of 64.
#[test]
fn dense_attention_in_fp32_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    let heads = (8, 8, 64);
    let packed = Dense::new(&[200; 4], &[200, 237, 274, 311], heads, DType::F32, true);
    check_dense(&mut bench, "dense, packed", &packed, false, None);
    let selves = Dense::new(&[200, 150, 90], &[200, 150, 90], heads, DType::F32, true);
    check_dense(&mut bench, "causal, packed", &selves, true, None);
    check_dense(
        &mut bench,
        "causal, packed, a window of 64",
        &selves,
        true,
        Some(64),
    );
    let one = Dense::new(&[300], &[900], heads, DType::F32, false);
    check_dense(&mut bench, "dense, one sequence", &one, false, None);
    let causal_one = Dense::new(&[700], &[700], heads, DType::F32, false);
    check_dense(&mut bench, "causal, one sequence", &causal_one, true, None);
}

/// FlashAttention-4's pass over BF16 packed sequences, 32 query heads over 4 of 128 and of 64,
/// causal over sequences that attend themselves and dense over sequences of other key counts.
#[test]
fn dense_attention_on_flash_attention_4_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    for head_dim in [128, 64] {
        let heads = (32, 4, head_dim);
        let dense = Dense::new(&[128; 3], &[300, 437, 574], heads, DType::BF16, true);
        check_dense(
            &mut bench,
            &format!("dense, heads of {head_dim}"),
            &dense,
            false,
            None,
        );
        let causal = Dense::new(&[300, 177, 64], &[300, 177, 64], heads, DType::BF16, true);
        check_dense(
            &mut bench,
            &format!("causal, heads of {head_dim}"),
            &causal,
            true,
            None,
        );
    }
}

// ---- sparse_attention -------------------------------------------------------------------------

/// A block-sparse case of `heads` heads of 128 over `tiles` query tiles and `blocks` key blocks of
/// `block` rows, each tile selecting up to `selected` blocks, the last key block partly valid.
struct Sparse {
    query: Tensor,
    key: Tensor,
    value: Tensor,
    indices: Tensor,
    counts: Tensor,
    valid: Tensor,
    block: u32,
}

impl Sparse {
    fn new(heads: usize, tiles: usize, blocks: usize, selected: usize, block: u32) -> Self {
        let rows = block as usize;
        let dims = |count| [count * rows, heads, 128];
        let mut indices = Vec::new();
        let mut counts = Vec::new();
        for head in 0..heads {
            for tile in 0..tiles {
                // Each tile reads a rotating window of blocks, some tiles fewer than `selected`.
                let count = (selected - (head + tile) % 2).max(1);
                counts.push(count as u32);
                for slot in 0..selected {
                    indices.push(((head * 3 + tile + slot * 2) % blocks) as u32);
                }
            }
        }
        let mut valid = vec![block; blocks];
        *valid.last_mut().unwrap() = block / 2 + 3;
        Self {
            query: random(&dims(tiles), 31, 1.0, DType::BF16),
            key: random(&dims(blocks), 32, 1.0, DType::BF16),
            value: random(&dims(blocks), 33, 1.0, DType::BF16),
            indices: Tensor::from_vec(indices, (heads, tiles, selected), &Device::Cpu).unwrap(),
            counts: Tensor::from_vec(counts, (heads, tiles), &Device::Cpu).unwrap(),
            valid: column(&valid),
            block,
        }
    }

    fn upload(&self, bench: &mut support::Bench) -> Self {
        Self {
            query: bench.upload(&self.query),
            key: bench.upload(&self.key),
            value: bench.upload(&self.value),
            indices: bench.upload(&self.indices),
            counts: bench.upload(&self.counts),
            valid: bench.upload(&self.valid),
            block: self.block,
        }
    }

    fn attend(&self) -> nn::Result<Tensor> {
        let (rows, heads, head_dim) = self.query.dims3()?;
        let scale = (head_dim as f32).sqrt().recip();
        if matches!(self.query.device(), Device::Cpu) {
            let block = self.block as usize;
            let q = self.query.to_dtype(DType::F32)?.to_vec3::<f32>()?;
            let k = self.key.to_dtype(DType::F32)?.to_vec3::<f32>()?;
            let v = self.value.to_dtype(DType::F32)?.to_vec3::<f32>()?;
            let indices = self.indices.to_vec3::<u32>()?;
            let counts = self.counts.to_vec2::<u32>()?;
            let valid = self.valid.to_vec1::<u32>()?;
            let mut out = vec![0.0_f32; rows * heads * head_dim];
            for h in 0..heads {
                for (r, q_row) in q.iter().enumerate() {
                    let tile = r / block;
                    let mut key_rows = Vec::new();
                    for &blk in &indices[h][tile][..counts[h][tile] as usize] {
                        let base = blk as usize * block;
                        key_rows.extend(base..base + valid[blk as usize] as usize);
                    }
                    if key_rows.is_empty() {
                        continue;
                    }
                    let mut peak = f32::NEG_INFINITY;
                    let mut scores = Vec::with_capacity(key_rows.len());
                    for &kr in &key_rows {
                        let dot: f32 = q_row[h].iter().zip(&k[kr][h]).map(|(a, b)| a * b).sum();
                        let s = dot * scale;
                        peak = peak.max(s);
                        scores.push(s);
                    }
                    let mut total = 0.0_f32;
                    let mut acc = vec![0.0_f32; head_dim];
                    for (&kr, &s) in key_rows.iter().zip(&scores) {
                        let w = (s - peak).exp();
                        total += w;
                        for (a, &val) in acc.iter_mut().zip(&v[kr][h]) {
                            *a += w * val;
                        }
                    }
                    let dst = (r * heads + h) * head_dim;
                    for d in 0..head_dim {
                        out[dst + d] = acc[d] / total;
                    }
                }
            }
            return Ok(
                Tensor::from_vec(out, (rows, heads, head_dim), &Device::Cpu)?
                    .to_dtype(DType::BF16)?,
            );
        }
        let out = ops::empty(self.query.shape(), DType::BF16)?;
        ops::call::<ops::attention::SparseAttention>(ops::attention::SparseArgs {
            query: ops::operand(&self.query)?,
            key: ops::operand(&self.key)?,
            value: ops::operand(&self.value)?,
            indices: ops::operand(&self.indices)?,
            counts: ops::operand(&self.counts)?,
            valid: ops::operand(&self.valid)?,
            lse: None,
            out: ops::operand(&out)?,
            block: self.block,
            scale,
        })?;
        Ok(out)
    }
}

/// The tcgen05 module at both blocks it compiles, over an odd and an even number of query tiles
/// (the pinned kernel pairs adjacent tiles).
#[test]
fn sparse_attention_on_tcgen05_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    for (block, tiles) in [(64, 5), (128, 4), (128, 3)] {
        let sparse = Sparse::new(4, tiles, 6, 3, block);
        let expected = sparse.attend().unwrap();
        let device = sparse.upload(&mut bench);
        let attended = bench.run(|| device.attend());
        assert_close(
            &format!("blocks of {block}, {tiles} query tiles"),
            &bench.download(&attended),
            &expected,
        );
    }
}

/// The tcgen05 module's softmax normalizer: the natural logarithm of each query row's sum of
/// exponentials over the keys it reads, which the CPU computes from the same selection.
#[test]
fn sparse_attention_writes_the_natural_log_normalizer() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    let (heads, tiles, block) = (2, 3, 64_u32);
    let sparse = Sparse::new(heads, tiles, 4, 2, block);
    let rows = tiles * block as usize;
    let scale = 128_f32.sqrt().recip();

    // The normalizer on the CPU: per head and query row, over the valid rows of the blocks the
    // row's tile reads.
    let query = sparse
        .query
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    let key = sparse
        .key
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    let indices = sparse.indices.to_vec3::<u32>().unwrap();
    let counts = sparse.counts.to_vec2::<u32>().unwrap();
    let valid = sparse.valid.to_vec1::<u32>().unwrap();
    let mut expected = vec![0_f32; heads * rows];
    for head in 0..heads {
        for row in 0..rows {
            let tile = row / block as usize;
            let mut scores = Vec::new();
            for &selected in &indices[head][tile][..counts[head][tile] as usize] {
                for place in 0..valid[selected as usize] as usize {
                    let key_row = selected as usize * block as usize + place;
                    let dot: f32 = (0..128)
                        .map(|d| query[row][head][d] * key[key_row][head][d])
                        .sum();
                    scores.push(dot * scale);
                }
            }
            let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = scores.iter().map(|score| (score - largest).exp()).sum();
            expected[head * rows + row] = largest + sum.ln();
        }
    }

    let device = sparse.upload(&mut bench);
    let (out, lse) = bench.run(|| {
        let out = ops::empty(device.query.shape(), DType::BF16)?;
        let lse = ops::empty((heads, rows), DType::F32)?;
        ops::call::<ops::attention::SparseAttention>(ops::attention::SparseArgs {
            query: ops::operand(&device.query)?,
            key: ops::operand(&device.key)?,
            value: ops::operand(&device.value)?,
            indices: ops::operand(&device.indices)?,
            counts: ops::operand(&device.counts)?,
            valid: ops::operand(&device.valid)?,
            lse: Some(ops::operand(&lse)?),
            out: ops::operand(&out)?,
            block,
            scale,
        })?;
        Ok((out, lse))
    });

    assert_close(
        "the output beside its normalizer",
        &bench.download(&out),
        &sparse.attend().unwrap(),
    );
    let lse = bench
        .download(&lse)
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (index, (device, cpu)) in lse.iter().zip(&expected).enumerate() {
        assert!(
            (device - cpu).abs() <= 1e-3 * cpu.abs().max(1.0),
            "row {index}: {device} against {cpu}"
        );
    }
}
