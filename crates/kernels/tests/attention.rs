//! The attention kernels on the device, against the CPU's computation of the same functions.
//!
//! Each check runs one of `nn`'s attention functions on device tensors, which resolves its kernel
//! in the built-in registry, compiles the module it reaches and launches it, and compares the
//! result with the function on the CPU tensors it uploaded. The allowance is the output's own
//! rounding plus the FP32 reductions' (`tolerance`): two implementations of a convex combination
//! of values accumulated in FP32 differ by a few units of the output's last place.

#![cfg(test)]

mod support;

use nn::{DType, Device, KvCache, KvPlanes, Phase, Tensor, TokenBatch, functional};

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

// ---- paged_attention --------------------------------------------------------------------------

/// A paged batch and its cache: rows of `seq_lens` keys over pages of `page` tokens of `kv_heads`
/// heads of `head_dim`, each row's pages its own, with `queries[row]` queries at its end.
struct Paged {
    batch: TokenBatch,
    cache: KvCache,
    query: Tensor,
}

impl Paged {
    /// The case on the CPU, its planes and queries of [`values`] in `query` and `cache` types
    /// (an E4M3 cache with one scale per page).
    #[allow(clippy::too_many_arguments)]
    fn new(
        phase: Phase,
        seq_lens: &[u32],
        queries: &[u32],
        (q_heads, kv_heads, head_dim): (usize, usize, usize),
        page: u32,
        query: DType,
        cache: DType,
    ) -> Self {
        let rows = seq_lens.len();
        let width = seq_lens
            .iter()
            .map(|length| length.div_ceil(page))
            .max()
            .unwrap() as usize;
        let pages = rows * width;
        // Row `r` owns pages `[r · width, (r + 1) · width)`, in reverse order within the row,
        // so a table entry and its column differ.
        let table: Vec<u32> = (0..rows)
            .flat_map(|row| {
                (0..width)
                    .rev()
                    .map(move |column| (row * width + column) as u32)
            })
            .collect();
        let block_tables = column(&table).reshape((rows, width)).unwrap();

        let plane = |seed| -> (Tensor, Option<Tensor>) {
            let dims = [pages, page as usize, kv_heads, head_dim];
            if cache == DType::F8E4M3 {
                // Each page holds `x / scale`, its scale between 1/4 and 1/2.
                let scales: Vec<f32> = values(pages, seed + 7, 0.125)
                    .iter()
                    .map(|x| 0.375 + x)
                    .collect();
                let scale = Tensor::from_vec(scales, (pages, 1, 1, 1), &Device::Cpu).unwrap();
                (random(&dims, seed, 2.0, DType::F8E4M3), Some(scale))
            } else {
                (random(&dims, seed, 1.0, cache), None)
            }
        };
        let (key, key_scale) = plane(11);
        let (value, value_scale) = plane(12);
        let flags = || Tensor::ones((pages, 1, 1, 1), DType::U8, &Device::Cpu).unwrap();

        let tokens: u32 = match phase {
            Phase::Decode => rows as u32,
            _ => queries.iter().sum(),
        };
        let mut offsets = vec![0_u32];
        for count in queries {
            offsets.push(offsets.last().unwrap() + count);
        }
        let max_kv_len = (width as u32 * page).max(page);
        let batch = TokenBatch {
            positions: Tensor::zeros(tokens as usize, DType::I32, &Device::Cpu).unwrap(),
            slot_mapping: column(&vec![0; tokens as usize]),
            seq_lens: column(seq_lens),
            query_offsets: column(&offsets),
            logits_rows: column(&vec![0; rows]),
            phase,
            page_size: page,
            num_tokens: tokens,
            max_kv_len,
            draft_lens: None,
            rope_positions: None,
            image_rows: None,
            live_tokens: None,
            token_ids: None,
            token_history: None,
        };
        let cache = KvCache {
            block_tables,
            page_size: page,
            layers: vec![KvPlanes {
                key,
                value,
                key_initialized: flags(),
                value_initialized: flags(),
                key_scale,
                value_scale,
                index_keys: None,
            }],
            // trtllm-gen's arena: the decode's counters, zero, then its split-key scratch.
            workspace: Tensor::zeros(512 << 20, DType::U8, &Device::Cpu).unwrap(),
        };
        let query = random(&[tokens as usize, q_heads, head_dim], 13, 1.0, query);
        Self {
            batch,
            cache,
            query,
        }
    }

    /// The same case with every tensor on the bench's device.
    fn upload(&self, bench: &mut support::Bench) -> Self {
        let mut up = |tensor: &Tensor| bench.upload(tensor);
        let batch = TokenBatch {
            positions: up(&self.batch.positions),
            slot_mapping: up(&self.batch.slot_mapping),
            seq_lens: up(&self.batch.seq_lens),
            query_offsets: up(&self.batch.query_offsets),
            logits_rows: up(&self.batch.logits_rows),
            ..self.batch.clone()
        };
        let planes = &self.cache.layers[0];
        let cache = KvCache {
            block_tables: up(&self.cache.block_tables),
            page_size: self.cache.page_size,
            layers: vec![KvPlanes {
                key: up(&planes.key),
                value: up(&planes.value),
                key_initialized: up(&planes.key_initialized),
                value_initialized: up(&planes.value_initialized),
                key_scale: planes.key_scale.as_ref().map(&mut up),
                value_scale: planes.value_scale.as_ref().map(&mut up),
                index_keys: planes.index_keys.as_ref().map(&mut up),
            }],
            workspace: up(&self.cache.workspace),
        };
        Self {
            batch,
            cache,
            query: up(&self.query),
        }
    }

    /// The attention of the case's queries, at the scale of one over the root of the head.
    fn attend(&self) -> nn::Result<Tensor> {
        let scale = (self.query.dims()[2] as f32).sqrt().recip();
        functional::paged_attention(
            &self.query,
            &self.batch,
            &self.cache,
            0,
            scale,
            None,
            self.batch.max_kv_len,
        )
    }
}

/// Runs a paged case on the device and on the CPU and compares them; the kernel is the one the
/// case's key resolves to.
fn check_paged(bench: &mut support::Bench, case: &str, paged: &Paged) {
    let expected = paged.attend().unwrap();
    let device = paged.upload(bench);
    let attended = bench.run(|| device.attend());
    let attended = bench.download(&attended);
    if paged.batch.phase == Phase::Prefill {
        // Every query token is a row's: no padding to compare.
        assert_eq!(attended.dims()[0], paged.batch.tokens(), "{case}");
    }
    assert_close(case, &attended, &expected);
}

/// trtllm-gen's kernels for a cache of the queries' own type, at its head and page widths: a
/// decode of eight rows of three to four thousand keys, 32 query heads over 4, and a causal
/// prefill of two rows whose queries end their keys.
#[test]
fn paged_attention_on_trtllm_gen_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    let lengths: Vec<u32> = (0..8).map(|row| 3000 + row * 137).collect();
    for dtype in [DType::BF16, DType::F16] {
        let decode = Paged::new(
            Phase::Decode,
            &lengths,
            &[1; 8],
            (32, 4, 128),
            64,
            dtype,
            dtype,
        );
        check_paged(&mut bench, &format!("{dtype:?} decode"), &decode);
    }
    let prefill = Paged::new(
        Phase::Prefill,
        &[300, 200],
        &[100, 60],
        (32, 4, 128),
        64,
        DType::BF16,
        DType::BF16,
    );
    check_paged(&mut bench, "BF16 prefill", &prefill);
    let narrow = Paged::new(
        Phase::Decode,
        &[700, 90, 1],
        &[1; 3],
        (16, 2, 64),
        16,
        DType::BF16,
        DType::BF16,
    );
    check_paged(&mut bench, "BF16 decode, heads of 64, pages of 16", &narrow);
}

/// The Triton programs for the caches trtllm-gen's kernels do not read: an E4M3 page with one
/// scale per page and an F16 cache of BF16 queries, in both phases.
#[test]
fn paged_attention_on_the_triton_programs_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    for cache in [DType::F8E4M3, DType::F16] {
        let decode = Paged::new(
            Phase::Decode,
            &[513, 64, 7],
            &[1; 3],
            (32, 4, 128),
            64,
            DType::BF16,
            cache,
        );
        check_paged(&mut bench, &format!("{cache:?} decode"), &decode);
        let prefill = Paged::new(
            Phase::Prefill,
            &[200, 70],
            &[50, 70],
            (32, 4, 128),
            64,
            DType::BF16,
            cache,
        );
        check_paged(&mut bench, &format!("{cache:?} prefill"), &prefill);
    }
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
        let keys = self.key.dims()[0] as u32;
        match &self.offsets {
            Some((q, k)) => functional::dense_attention_varlen(
                &self.query,
                &self.key,
                &self.value,
                q,
                k,
                None,
                keys,
                scale,
                causal,
                window,
            ),
            None => functional::dense_attention(
                &self.query,
                &self.key,
                &self.value,
                scale,
                causal,
                window,
            ),
        }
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
        functional::sparse_attention(
            (&self.query, &self.key, &self.value),
            (&self.indices, &self.counts),
            &self.valid,
            self.block,
            self.key.dims()[0] as u32,
            DType::BF16,
        )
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

// ---- index_scores and indexed_attention -------------------------------------------------------

/// A cache of index keys and planes for `rows` requests of `pages` pages each, and their tokens'
/// table rows.
struct Indexed {
    cache: KvCache,
    rows: Tensor,
}

impl Indexed {
    /// `tokens` tokens spread over `requests` requests, pages of `page` tokens holding `groups`
    /// index keys of `width` each, and planes of `kv_heads` heads of `head_dim`, BF16.
    fn new(
        requests: usize,
        pages: usize,
        page: u32,
        groups: usize,
        width: usize,
        (kv_heads, head_dim): (usize, usize),
        tokens: usize,
    ) -> Self {
        let total = requests * pages;
        let table: Vec<u32> = (0..total as u32).rev().collect();
        let flags = || Tensor::ones((total, 1, 1, 1), DType::U8, &Device::Cpu).unwrap();
        let cache = KvCache {
            block_tables: column(&table).reshape((requests, pages)).unwrap(),
            page_size: page,
            layers: vec![KvPlanes {
                key: random(
                    &[total, page as usize, kv_heads, head_dim],
                    41,
                    1.0,
                    DType::BF16,
                ),
                value: random(
                    &[total, page as usize, kv_heads, head_dim],
                    42,
                    1.0,
                    DType::BF16,
                ),
                key_initialized: flags(),
                value_initialized: flags(),
                key_scale: None,
                value_scale: None,
                index_keys: Some(random(&[total, groups, width], 43, 1.0, DType::BF16)),
            }],
            workspace: Tensor::zeros(64, DType::U8, &Device::Cpu).unwrap(),
        };
        let rows: Vec<u32> = (0..tokens).map(|token| (token % requests) as u32).collect();
        Self {
            cache,
            rows: column(&rows),
        }
    }

    fn upload(&self, bench: &mut support::Bench) -> Self {
        let planes = &self.cache.layers[0];
        Self {
            cache: KvCache {
                block_tables: bench.upload(&self.cache.block_tables),
                page_size: self.cache.page_size,
                layers: vec![KvPlanes {
                    key: bench.upload(&planes.key),
                    value: bench.upload(&planes.value),
                    key_initialized: bench.upload(&planes.key_initialized),
                    value_initialized: bench.upload(&planes.value_initialized),
                    key_scale: None,
                    value_scale: None,
                    index_keys: planes.index_keys.as_ref().map(|keys| bench.upload(keys)),
                }],
                workspace: bench.upload(&self.cache.workspace),
            },
            rows: bench.upload(&self.rows),
        }
    }
}

/// `index_scores` over requests of eight pages of sixteen groups of index keys, each token seeing
/// another number of leading groups (none, some, all of its table).
#[test]
fn index_scores_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    let tokens = 7;
    let indexed = Indexed::new(3, 8, 64, 16, 128, (2, 128), tokens);
    let query = random(&[tokens, 4, 128], 44, 1.0, DType::BF16);
    let visible = column(&[0, 1, 17, 64, 100, 127, 128]);

    let expected =
        functional::index_scores(&query, &indexed.cache, 0, &indexed.rows, &visible).unwrap();
    let device = indexed.upload(&mut bench);
    let (query, visible) = (bench.upload(&query), bench.upload(&visible));
    let scores =
        bench.run(|| functional::index_scores(&query, &device.cache, 0, &device.rows, &visible));
    let scores = bench.download(&scores);

    // The hidden columns are `-inf` on both sides; the others are FP32 sums of 4 · 128 products.
    let (device, cpu) = (
        scores.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        expected.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
    );
    let largest = cpu
        .iter()
        .filter(|x| x.is_finite())
        .fold(1.0_f32, |most, x| most.max(x.abs()));
    for (index, (device, cpu)) in device.iter().zip(&cpu).enumerate() {
        if cpu.is_finite() {
            assert!(
                (device - cpu).abs() <= 1e-5 * largest,
                "column {index}: {device} against {cpu}"
            );
        } else {
            assert_eq!(*device, f32::NEG_INFINITY, "column {index}");
        }
    }
}

/// `indexed_attention` over selections of 40 columns, some entries naming no token and one row
/// naming none at all, 24 query heads over 2 of 128.
#[test]
fn indexed_attention_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    let (tokens, columns) = (5, 40);
    let indexed = Indexed::new(2, 4, 64, 16, 128, (2, 128), tokens);
    let query = random(&[tokens, 24, 128], 45, 1.0, DType::BF16);
    let selection: Vec<i32> = (0..tokens * columns)
        .map(|entry| {
            let (token, slot) = (entry / columns, entry % columns);
            match token {
                // A row whose selection names nothing receives zeros.
                3 => -1,
                _ if slot % 7 == 3 => -1,
                _ => ((slot * 6 + token * 11) % 256) as i32,
            }
        })
        .collect();
    let selection = Tensor::from_vec(selection, (tokens, columns), &Device::Cpu).unwrap();
    let scale = 128_f32.sqrt().recip();

    let expected =
        functional::indexed_attention(&query, &indexed.cache, 0, &indexed.rows, &selection, scale)
            .unwrap();
    let device = indexed.upload(&mut bench);
    let (query, selection) = (bench.upload(&query), bench.upload(&selection));
    let attended = bench.run(|| {
        functional::indexed_attention(&query, &device.cache, 0, &device.rows, &selection, scale)
    });
    assert_close("indexed attention", &bench.download(&attended), &expected);
}
