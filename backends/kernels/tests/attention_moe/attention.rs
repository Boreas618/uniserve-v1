//! The attention kernels on the device, against the CPU's computation of the same functions.
//!
//! Each check runs one of `nn`'s attention functions on device tensors, which resolves its kernel
//! in the built-in registry, compiles the module it reaches and launches it, and compares the
//! result with the function on the CPU tensors it uploaded. The allowance is the output's own
//! rounding plus the FP32 reductions' (`tolerance`): two implementations of a convex combination
//! of values accumulated in FP32 differ by a few units of the output's last place.

#![cfg(test)]

use crate::support;

use nn::{DType, Device, Tensor, TokenBatch, functional};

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

/// One layer of an appended context over its blocks, as the base lends it, with the block tables
/// of the batch's rows and the attention's workspace.
struct Layer {
    block_tables: Tensor,
    key: Tensor,
    value: Tensor,
    key_scale: Option<Tensor>,
    value_scale: Option<Tensor>,
    index_keys: Option<Tensor>,
    workspace: Tensor,
}

impl Layer {
    /// The same layer with every tensor on the bench's device.
    fn upload(&self, bench: &mut support::Bench) -> Self {
        let mut up = |tensor: &Tensor| bench.upload(tensor);
        Self {
            block_tables: up(&self.block_tables),
            key: up(&self.key),
            value: up(&self.value),
            key_scale: self.key_scale.as_ref().map(&mut up),
            value_scale: self.value_scale.as_ref().map(&mut up),
            index_keys: self.index_keys.as_ref().map(&mut up),
            workspace: up(&self.workspace),
        }
    }
}

/// A paged batch and its cache: rows of `seq_lens` keys over pages of `page` tokens of `kv_heads`
/// heads of `head_dim`, each row's pages its own, with `queries[row]` queries at its end.
struct Paged {
    batch: TokenBatch,
    cache: Layer,
    query: Tensor,
}

impl Paged {
    /// The case on the CPU, its planes and queries of [`values`] in `query` and `cache` types
    /// (an E4M3 cache with one scale per page).
    #[allow(clippy::too_many_arguments)]
    fn new(
        decode: bool,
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
        let tokens: u32 = queries.iter().sum();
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
            decode,
            page_size: page,
            num_tokens: tokens,
            max_kv_len,
            draft_lens: None,
            rope_positions: None,
            image_rows: None,
            live_tokens: None,
            token_ids: None,
            token_history: None,
            state_offsets: None,
            state_lens: None,
            state_blocks: None,
            checkpoints: None,
            checkpoint_blocks: None,
            token_blocks: None,
        };
        let cache = Layer {
            block_tables,
            key,
            value,
            key_scale,
            value_scale,
            index_keys: None,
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
        let query = up(&self.query);
        Self {
            batch,
            cache: self.cache.upload(bench),
            query,
        }
    }

    /// The attention of the case's queries, at the scale of one over the root of the head.
    fn attend(&self) -> nn::Result<Tensor> {
        let scale = (self.query.dims()[2] as f32).sqrt().recip();
        let cache = &self.cache;
        functional::paged_attention(
            &self.query,
            &self.batch,
            (&cache.key, &cache.value),
            (cache.key_scale.as_ref(), cache.value_scale.as_ref()),
            (&cache.block_tables, &cache.workspace),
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
    if !paged.batch.decode {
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
        let decode = Paged::new(true, &lengths, &[1; 8], (32, 4, 128), 64, dtype, dtype);
        check_paged(&mut bench, &format!("{dtype:?} decode"), &decode);
    }
    let prefill = Paged::new(
        false,
        &[300, 200],
        &[100, 60],
        (32, 4, 128),
        64,
        DType::BF16,
        DType::BF16,
    );
    check_paged(&mut bench, "BF16 prefill", &prefill);
    let narrow = Paged::new(
        true,
        &[700, 90, 1],
        &[1; 3],
        (16, 2, 64),
        16,
        DType::BF16,
        DType::BF16,
    );
    check_paged(&mut bench, "BF16 decode, heads of 64, pages of 16", &narrow);

    // Multi-token speculative verification (`max_q_len = 4`, Qwen3.6 head_dim=256, GQA 16/2 & 4/1)
    // runs trtllm-gen grouped-Q generation FMHA in a single KV pass.
    let verify = Paged::new(
        true,
        &[3000, 3137, 512, 129, 33, 36, 42, 28],
        &[4; 8],
        (16, 2, 256),
        64,
        DType::BF16,
        DType::BF16,
    );
    check_paged(
        &mut bench,
        "BF16 multi-Q verify decode TP1 (q_len=4, 16/2, head_dim=256, page=64)",
        &verify,
    );
    let verify_tp4 = Paged::new(
        true,
        &[3000, 3137, 512, 129, 33, 36, 42, 28],
        &[4; 8],
        (4, 1, 256),
        64,
        DType::BF16,
        DType::BF16,
    );
    check_paged(
        &mut bench,
        "BF16 multi-Q verify decode TP4 (q_len=4, 4/1, head_dim=256, page=64)",
        &verify_tp4,
    );
}

/// Dynamic GPU-side Cascade Prefix-Sharing Attention (`batch >= 16`): verifies BOTH the shared
/// prefix fast path (with padding rows `seq_len = 0` and grouped-Q `q_len = 4`) AND the dynamic
/// fallback to `trtllm-gen` when rows share no prefix.
#[test]
fn paged_attention_cascade_shared_prefix_and_fallback_match_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    // Case 1: 16 rows (14 active + 2 padded seq_len=0) sharing 8 prefix pages (512 tokens)
    // plus distinct per-row suffixes, q_len = 4 (Qwen3.6 TP4: 4/1 heads, head_dim=256, page=64).
    let page = 64_u32;
    let shared_pages = 8_usize;
    let suffix_pages = 3_usize;
    let width = shared_pages + suffix_pages;
    let rows = 16_usize;
    let q_len = 4_u32;
    let seq_lens: Vec<u32> = (0..rows)
        .map(|r| {
            if r >= 14 {
                0
            } else {
                (shared_pages as u32) * page + 12 + (r as u32 * 13)
            }
        })
        .collect();
    let total_pages = shared_pages + rows * suffix_pages;
    let mut table = Vec::with_capacity(rows * width);
    for r in 0..rows {
        for p in 0..shared_pages {
            table.push(p as u32);
        }
        for s in 0..suffix_pages {
            table.push((shared_pages + r * suffix_pages + s) as u32);
        }
    }
    let queries = vec![q_len; rows];
    let tokens: u32 = queries.iter().sum();
    let mut offsets = vec![0_u32];
    for c in &queries {
        offsets.push(offsets.last().unwrap() + c);
    }
    let shared_case = Paged {
        batch: TokenBatch {
            positions: Tensor::zeros(tokens as usize, DType::I32, &Device::Cpu).unwrap(),
            slot_mapping: column(&vec![0; tokens as usize]),
            seq_lens: column(&seq_lens),
            query_offsets: column(&offsets),
            logits_rows: column(&vec![0; rows]),
            decode: true,
            page_size: page,
            num_tokens: tokens,
            max_kv_len: (width as u32) * page,
            draft_lens: None,
            rope_positions: None,
            image_rows: None,
            live_tokens: None,
            token_ids: None,
            token_history: None,
            state_offsets: None,
            state_lens: None,
            state_blocks: None,
            checkpoints: None,
            checkpoint_blocks: None,
            token_blocks: None,
        },
        cache: Layer {
            block_tables: column(&table).reshape((rows, width)).unwrap(),
            key: random(&[total_pages, page as usize, 1, 256], 41, 1.0, DType::BF16),
            value: random(&[total_pages, page as usize, 1, 256], 42, 1.0, DType::BF16),
            key_scale: None,
            value_scale: None,
            index_keys: None,
            workspace: Tensor::zeros(512 << 20, DType::U8, &Device::Cpu).unwrap(),
        },
        query: random(&[tokens as usize, 4, 256], 43, 1.0, DType::BF16),
    };
    check_paged(
        &mut bench,
        "Cascade shared-prefix TP4 verify (B=16, 14 active + 2 pad, 8 shared pages, q_len=4)",
        &shared_case,
    );

    // Case 2: 8 rows (7 active + 1 pad) sharing 8 prefix pages, TP1 (`16/2` heads, `kv_heads > 1`
    // exercising the Q permute + 2-way grouped-Gen merge), `q_len = 4`, AND a strided query view
    // (`q_stride_tokens > q_heads * head_dim`, matching fused QKV+Gate projections).
    {
        let rows = 8_usize;
        let q_len = 4_u32;
        let seq_lens: Vec<u32> = (0..rows)
            .map(|r| {
                if r == 7 {
                    0
                } else {
                    (shared_pages as u32) * page + 16 + (r as u32 * 19)
                }
            })
            .collect();
        let total_pages = shared_pages + rows * suffix_pages;
        let mut table = Vec::with_capacity(rows * width);
        for r in 0..rows {
            for p in 0..shared_pages {
                table.push(p as u32);
            }
            for s in 0..suffix_pages {
                table.push((shared_pages + r * suffix_pages + s) as u32);
            }
        }
        let queries = vec![q_len; rows];
        let tokens: u32 = queries.iter().sum();
        let mut offsets = vec![0_u32];
        for c in &queries {
            offsets.push(offsets.last().unwrap() + c);
        }
        // Fused layout `[tokens, 36, 256]` (16 Q + 16 Gate + 2 K + 2 V); slice leading 16 Q heads.
        let fused_qkvg = random(&[tokens as usize, 36, 256], 53, 1.0, DType::BF16);
        let strided_query = fused_qkvg.narrow(1, 0, 16).unwrap();
        let tp1_case = Paged {
            batch: TokenBatch {
                positions: Tensor::zeros(tokens as usize, DType::I32, &Device::Cpu).unwrap(),
                slot_mapping: column(&vec![0; tokens as usize]),
                seq_lens: column(&seq_lens),
                query_offsets: column(&offsets),
                logits_rows: column(&vec![0; rows]),
                decode: true,
                page_size: page,
                num_tokens: tokens,
                max_kv_len: (width as u32) * page,
                draft_lens: None,
                rope_positions: None,
                image_rows: None,
                live_tokens: None,
                token_ids: None,
                token_history: None,
                state_offsets: None,
                state_lens: None,
                state_blocks: None,
                checkpoints: None,
                checkpoint_blocks: None,
                token_blocks: None,
            },
            cache: Layer {
                block_tables: column(&table).reshape((rows, width)).unwrap(),
                key: random(&[total_pages, page as usize, 2, 256], 51, 1.0, DType::BF16),
                value: random(&[total_pages, page as usize, 2, 256], 52, 1.0, DType::BF16),
                key_scale: None,
                value_scale: None,
                index_keys: None,
                workspace: Tensor::zeros(512 << 20, DType::U8, &Device::Cpu).unwrap(),
            },
            query: strided_query,
        };
        let expected = tp1_case.attend().unwrap();
        let device_fused = bench.upload(&fused_qkvg);
        let device_q = device_fused.narrow(1, 0, 16).unwrap();
        let device = Paged {
            batch: TokenBatch {
                positions: bench.upload(&tp1_case.batch.positions),
                slot_mapping: bench.upload(&tp1_case.batch.slot_mapping),
                seq_lens: bench.upload(&tp1_case.batch.seq_lens),
                query_offsets: bench.upload(&tp1_case.batch.query_offsets),
                logits_rows: bench.upload(&tp1_case.batch.logits_rows),
                ..tp1_case.batch.clone()
            },
            cache: tp1_case.cache.upload(&mut bench),
            query: device_q,
        };
        let attended = bench.run(|| device.attend());
        assert_close(
            "Cascade shared-prefix TP1 verify with strided Q (B=8, 7 active + 1 pad, 16/2, q_len=4)",
            &bench.download(&attended),
            &expected,
        );
    }

    // Case 2b: 16 rows (15 active + 1 pad) sharing 12 prefix pages on TP1 (`16/2`, `num_groups=4`,
    // exercising Fast Path B Context Split-KV + parallel `cascade_find_common_kernel` + parallel
    // `q_tiled` copy on a strided fused-QKV+Gate query view).
    {
        let rows = 16_usize;
        let q_len = 4_u32;
        let sp = 12_usize;
        let suf = 3_usize;
        let w = sp + suf;
        let seq_lens: Vec<u32> = (0..rows)
            .map(|r| {
                if r == 15 {
                    0
                } else {
                    (sp as u32) * page + 10 + (r as u32 * 9)
                }
            })
            .collect();
        let total_pages = sp + rows * suf;
        let mut table = Vec::with_capacity(rows * w);
        for r in 0..rows {
            for p in 0..sp {
                table.push(p as u32);
            }
            for s in 0..suf {
                table.push((sp + r * suf + s) as u32);
            }
        }
        let queries = vec![q_len; rows];
        let tokens: u32 = queries.iter().sum();
        let mut offsets = vec![0_u32];
        for c in &queries {
            offsets.push(offsets.last().unwrap() + c);
        }
        let fused_qkvg = random(&[tokens as usize, 36, 256], 63, 1.0, DType::BF16);
        let strided_query = fused_qkvg.narrow(1, 0, 16).unwrap();
        let ctx_case = Paged {
            batch: TokenBatch {
                positions: Tensor::zeros(tokens as usize, DType::I32, &Device::Cpu).unwrap(),
                slot_mapping: column(&vec![0; tokens as usize]),
                seq_lens: column(&seq_lens),
                query_offsets: column(&offsets),
                logits_rows: column(&vec![0; rows]),
                decode: true,
                page_size: page,
                num_tokens: tokens,
                max_kv_len: (w as u32) * page,
                draft_lens: None,
                rope_positions: None,
                image_rows: None,
                live_tokens: None,
                token_ids: None,
                token_history: None,
                state_offsets: None,
                state_lens: None,
                state_blocks: None,
                checkpoints: None,
                checkpoint_blocks: None,
                token_blocks: None,
            },
            cache: Layer {
                block_tables: column(&table).reshape((rows, w)).unwrap(),
                key: random(&[total_pages, page as usize, 2, 256], 61, 1.0, DType::BF16),
                value: random(&[total_pages, page as usize, 2, 256], 62, 1.0, DType::BF16),
                key_scale: None,
                value_scale: None,
                index_keys: None,
                workspace: Tensor::zeros(512 << 20, DType::U8, &Device::Cpu).unwrap(),
            },
            query: strided_query,
        };
        let expected = ctx_case.attend().unwrap();
        let device_fused = bench.upload(&fused_qkvg);
        let device_q = device_fused.narrow(1, 0, 16).unwrap();
        let device = Paged {
            batch: TokenBatch {
                positions: bench.upload(&ctx_case.batch.positions),
                slot_mapping: bench.upload(&ctx_case.batch.slot_mapping),
                seq_lens: bench.upload(&ctx_case.batch.seq_lens),
                query_offsets: bench.upload(&ctx_case.batch.query_offsets),
                logits_rows: bench.upload(&ctx_case.batch.logits_rows),
                ..ctx_case.batch.clone()
            },
            cache: ctx_case.cache.upload(&mut bench),
            query: device_q,
        };
        let attended = bench.run(|| device.attend());
        assert_close(
            "Cascade Context Split-KV TP1 verify with strided Q (B=16, 15 active + 1 pad, 16/2, q_len=4)",
            &bench.download(&attended),
            &expected,
        );
    }

    // Case 3: 16 rows with NO shared prefix (every row owns disjoint pages -> use_cascade = 0,
    // dynamically falls back to trtllm-gen).
    let no_shared_lens: Vec<u32> = (0..16).map(|r| 320 + r * 37).collect();
    let fallback_case = Paged::new(
        true,
        &no_shared_lens,
        &[4; 16],
        (4, 1, 256),
        64,
        DType::BF16,
        DType::BF16,
    );
    check_paged(
        &mut bench,
        "Cascade fallback to trtllm-gen when no shared prefix (B=16, q_len=4)",
        &fallback_case,
    );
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
            true,
            &[513, 64, 7],
            &[1; 3],
            (32, 4, 128),
            64,
            DType::BF16,
            cache,
        );
        check_paged(&mut bench, &format!("{cache:?} decode"), &decode);
        let prefill = Paged::new(
            false,
            &[200, 70],
            &[50, 70],
            (32, 4, 128),
            64,
            DType::BF16,
            cache,
        );
        check_paged(&mut bench, &format!("{cache:?} prefill"), &prefill);
        // Multi-query speculative verification (`q_len = 4`, batch > 1) routes through the
        // prefill Triton program in unpacked mode with `max_q_len = tokens / batch`.
        let verify = Paged::new(
            true,
            &[513, 192, 64, 12],
            &[4; 4],
            (8, 1, 256),
            64,
            DType::BF16,
            cache,
        );
        check_paged(&mut bench, &format!("{cache:?} multi-Q verify"), &verify);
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

// ---- index_scores and indexed_attention -------------------------------------------------------

/// A cache of index keys and planes for `rows` requests of `pages` pages each, and their tokens'
/// table rows.
struct Indexed {
    cache: Layer,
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
        let cache = Layer {
            block_tables: column(&table).reshape((requests, pages)).unwrap(),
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
            key_scale: None,
            value_scale: None,
            index_keys: Some(random(&[total, groups, width], 43, 1.0, DType::BF16)),
            workspace: Tensor::zeros(64, DType::U8, &Device::Cpu).unwrap(),
        };
        let rows: Vec<u32> = (0..tokens).map(|token| (token % requests) as u32).collect();
        Self {
            cache,
            rows: column(&rows),
        }
    }

    fn upload(&self, bench: &mut support::Bench) -> Self {
        Self {
            cache: self.cache.upload(bench),
            rows: bench.upload(&self.rows),
        }
    }

    /// The scores of `query` over the case's index keys, `visible` leading groups each.
    fn scores(&self, query: &Tensor, visible: &Tensor) -> nn::Result<Tensor> {
        let keys = self.cache.index_keys.as_ref().unwrap();
        functional::index_scores(query, keys, &self.cache.block_tables, &self.rows, visible)
    }

    /// The attention of `query` over the tokens `selection` names.
    fn attend(&self, query: &Tensor, selection: &Tensor, scale: f32) -> nn::Result<Tensor> {
        let planes = (&self.cache.key, &self.cache.value);
        functional::indexed_attention(
            query,
            planes,
            &self.cache.block_tables,
            &self.rows,
            selection,
            scale,
        )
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

    let expected = indexed.scores(&query, &visible).unwrap();
    let device = indexed.upload(&mut bench);
    let (query, visible) = (bench.upload(&query), bench.upload(&visible));
    let scores = bench.run(|| device.scores(&query, &visible));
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

    let expected = indexed.attend(&query, &selection, scale).unwrap();
    let device = indexed.upload(&mut bench);
    let (query, selection) = (bench.upload(&query), bench.upload(&selection));
    let attended = bench.run(|| device.attend(&query, &selection, scale));
    assert_close("indexed attention", &bench.download(&attended), &expected);
}
