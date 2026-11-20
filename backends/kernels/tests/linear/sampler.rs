//! The draw's kernel on the device: `sampling_from_logits` draws the token the operator's rule
//! names, against the CPU's computation of the same rule, and its tokens over evenly spaced draws
//! reproduce an independent reference distribution.
//!
//! The rule (`ops::sampler::SamplingFromLogits`) is integer arithmetic, so a device token is held
//! to the CPU's exactly. The cases reach every way the kernel finds a boundary: a top-k width or a
//! nucleus whose candidates it lists in shared memory, a width or a nucleus too wide to list
//! (selected digit by digit over the row), a row drawn whole, min-p, a width that cuts a group of
//! equal logits, rows that are not 16-byte aligned, a vocabulary narrower than one chunk, and the
//! rows that keep nothing usable.

// The checks unwrap; clippy's test detection needs the crate to say it is a test crate.
#![cfg(test)]

use crate::support;

use nn::{Device, Tensor};

/// The vocabulary of the checkpoint the sampler serves.
const VOCABULARY: usize = 151_936;

/// The columns of a row of request parameters, and the three the draw reads.
const PARAMETER_COLUMNS: usize = 8;
const TOP_K: usize = 1;
const TOP_P: usize = 2;
const MIN_P: usize = 3;

/// The draws of every case: the bottom and the top of the unit interval and a spread between.
const DRAWS: [f32; 5] = [0.0, 0.123, 0.5, 0.876, (16_777_215.0 / 16_777_216.0)];

/// A deterministic stream of values (SplitMix64).
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A value uniform in `[0, 1)`.
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// A standard normal value (Box–Muller).
    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

/// `rows` rows shaped like a language model's logits at `temperature`: a broad body and a few dozen
/// tokens well above it.
fn language(rows: usize, vocabulary: usize, seed: u64, temperature: f64) -> Vec<Vec<f32>> {
    let mut stream = Stream(seed);
    (0..rows)
        .map(|_| {
            let mut row: Vec<f64> = (0..vocabulary).map(|_| stream.normal() * 2.5).collect();
            for _ in 0..64 {
                let token = (stream.next() % vocabulary as u64) as usize;
                row[token] += stream.uniform() * 12.0 + 6.0;
            }
            row.iter()
                .map(|value| (value / temperature) as f32)
                .collect()
        })
        .collect()
}

/// A row whose largest logits are 200 equal ones, then 3000 equal ones.
fn tied(vocabulary: usize) -> Vec<f32> {
    let mut row = vec![0.0; vocabulary];
    row[100..300].fill(5.0);
    row[4000..7000].fill(4.0);
    row
}

/// A row's top-k width, nucleus threshold and min-p threshold.
type Filters = (f32, f32, f32);

/// The request parameters of one row stating `(top_k, top_p, min_p)`, at a temperature of one.
fn parameters((top_k, top_p, min_p): Filters) -> [f32; PARAMETER_COLUMNS] {
    let mut row = [0.0; PARAMETER_COLUMNS];
    row[0] = 1.0;
    row[TOP_K] = top_k;
    row[TOP_P] = top_p;
    row[MIN_P] = min_p;
    row
}

/// The CPU tensor of `rows`, `[rows, width]`.
fn matrix(rows: &[Vec<f32>]) -> Tensor {
    let width = rows[0].len();
    let flat: Vec<f32> = rows.iter().flatten().copied().collect();
    Tensor::from_vec(flat, (rows.len(), width), &Device::Cpu).unwrap()
}

/// The CPU tensor of one row of parameters for each of `filters`.
fn parameter_rows(filters: &[Filters]) -> Tensor {
    let flat: Vec<f32> = filters
        .iter()
        .flat_map(|filter| parameters(*filter))
        .collect();
    Tensor::from_vec(flat, (filters.len(), PARAMETER_COLUMNS), &Device::Cpu).unwrap()
}

/// The tokens and validity flags `logits` draw on the device and on the CPU, under one row of
/// `filters` each and `draws`.
fn drawn(
    bench: &mut support::Bench,
    logits: &[Vec<f32>],
    filters: &[Filters],
    draws: &[f32],
) -> [(Vec<u32>, Vec<i32>); 2] {
    let (logits, parameters) = (matrix(logits), parameter_rows(filters));
    let draws = Tensor::from_slice(draws, draws.len(), &Device::Cpu).unwrap();
    let read = |(tokens, valid): (Tensor, Tensor)| {
        (
            tokens.to_vec1::<u32>().unwrap(),
            valid.to_vec1::<i32>().unwrap(),
        )
    };

    let expected = nn::functional::sampling_from_logits(&logits, &parameters, &draws).unwrap();

    let (logits, parameters, draws) = (
        bench.upload(&logits),
        bench.upload(&parameters),
        bench.upload(&draws),
    );
    let (tokens, valid) =
        bench.run(|| nn::functional::sampling_from_logits(&logits, &parameters, &draws));
    let got = (bench.download(&tokens), bench.download(&valid));

    [read(got), read(expected)]
}

#[test]
fn every_row_draws_the_rules_token() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    // The rows' logits (a language model's at a temperature, or tied rows), their filters, and
    // the path through the kernel they take.
    let cases: [(&str, Option<f64>, Filters); 12] = [
        (
            "the defaults, top-k 20 and top-p 0.95",
            Some(0.6),
            (20.0, 0.95, 0.0),
        ),
        ("a nucleus alone, listed", Some(0.6), (0.0, 0.95, 0.0)),
        ("a top-k alone, listed", Some(1.0), (50.0, 1.0, 0.0)),
        ("a width too wide to list", Some(0.6), (5000.0, 0.95, 0.0)),
        (
            "a flat nucleus, too wide to list",
            Some(20.0),
            (0.0, 0.99, 0.0),
        ),
        ("the whole row", Some(1.0), (0.0, 1.0, 0.0)),
        ("min-p over the whole row", Some(1.0), (0.0, 1.0, 0.05)),
        ("min-p binding under a nucleus", Some(0.6), (0.0, 0.9, 0.3)),
        ("every filter at once", Some(1.5), (40.0, 0.8, 0.05)),
        (
            "a width that cuts equal logits, listed",
            None,
            (250.0, 1.0, 0.0),
        ),
        (
            "a width that cuts equal logits, too wide to list",
            None,
            (2500.0, 0.97, 0.0),
        ),
        (
            "a nucleus that ends among equal logits",
            None,
            (0.0, 0.97, 0.0),
        ),
    ];
    for (seed, (case, temperature, filters)) in cases.into_iter().enumerate() {
        let logits = match temperature {
            Some(temperature) => language(DRAWS.len(), VOCABULARY, seed as u64, temperature),
            None => vec![tied(9000); DRAWS.len()],
        };
        let [got, expected] = drawn(&mut bench, &logits, &[filters; DRAWS.len()], &DRAWS);
        assert_eq!(got, expected, "{case}");
        assert!(expected.1.iter().all(|&flag| flag == 1), "{case}");
    }
}

#[test]
fn rows_off_alignment_and_narrower_than_a_chunk_draw_the_rules_token() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    // A vocabulary of 1001 puts every odd row off a 16-byte boundary; one of 7 is narrower than
    // one chunk of 128 tokens.
    let filters = [
        (20.0, 0.95, 0.0),
        (0.0, 0.9, 0.0),
        (3.0, 1.0, 0.0),
        (0.0, 1.0, 0.1),
    ];
    for vocabulary in [1001, 7] {
        let logits = language(4, vocabulary, 11, 1.0);
        let [got, expected] = drawn(&mut bench, &logits, &filters, &[0.3, 0.6, 0.9, 0.0]);
        assert_eq!(got, expected, "a vocabulary of {vocabulary}");
    }
}

#[test]
fn a_row_that_keeps_nothing_usable_reports_it() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let vocabulary = 300;
    let line: Vec<f32> = (0..vocabulary)
        .map(|index| -3.0 + 6.0 * index as f32 / (vocabulary - 1) as f32)
        .collect();
    let mut logits = vec![line; 7];
    logits[0].fill(f32::NEG_INFINITY);
    logits[1][17] = f32::NAN;
    logits[2][5] = f32::INFINITY;
    let filters = [
        (0.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (20.0, 1.0, 0.0),
        (0.5, 1.0, 0.0),
        (0.0, -0.1, 0.0),
        (0.0, 1.0, 2.0),
        (0.0, 1.0, 0.0),
    ];

    let [got, expected] = drawn(&mut bench, &logits, &filters, &[0.5; 7]);

    // A row of no finite logit, a NaN or +inf among the candidates, a width below one, a negative
    // nucleus and a min-p above one keep nothing.
    assert_eq!(got, expected);
    assert_eq!(got.1, [0, 0, 0, 0, 0, 0, 1]);
    assert_eq!(got.0[..6], [0; 6]);
}

/// The distribution vLLM's sampler draws from, in FP64: the top-k mask of the sorted logits, the
/// top-p mask of their ascending cumulative softmax (a token is dropped when the mass at or below
/// it is at most `1 − top_p`), then min-p against the largest probability.
fn reference(row: &[f32], (top_k, top_p, min_p): Filters) -> Vec<f64> {
    let mut logits: Vec<f64> = row.iter().map(|&value| f64::from(value)).collect();
    if top_k > 0.0 {
        let mut sorted = logits.clone();
        sorted.sort_by(|left, right| right.total_cmp(left));
        let kth = sorted[top_k as usize - 1];
        for logit in &mut logits {
            if *logit < kth {
                *logit = f64::NEG_INFINITY;
            }
        }
    }

    let softmax = |logits: &[f64]| {
        let largest = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let masses: Vec<f64> = logits.iter().map(|logit| (logit - largest).exp()).collect();
        let total: f64 = masses.iter().sum();
        masses
            .into_iter()
            .map(|mass| mass / total)
            .collect::<Vec<f64>>()
    };
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&left, &right| logits[left].total_cmp(&logits[right]));
    let ascending: Vec<f64> = order.iter().map(|&token| logits[token]).collect();
    let mut cumulative = 0.0;
    for (position, probability) in softmax(&ascending).into_iter().enumerate() {
        cumulative += probability;
        if cumulative <= 1.0 - f64::from(top_p) && position + 1 < order.len() {
            logits[order[position]] = f64::NEG_INFINITY;
        }
    }

    let mut probabilities = softmax(&logits);
    if min_p > 0.0 {
        let floor = probabilities.iter().copied().fold(0.0, f64::max) * f64::from(min_p);
        for probability in &mut probabilities {
            if *probability < floor {
                *probability = 0.0;
            }
        }
        let total: f64 = probabilities.iter().sum();
        probabilities
            .iter_mut()
            .for_each(|probability| *probability /= total);
    }
    probabilities
}

#[test]
fn evenly_spaced_draws_reproduce_the_reference_distribution() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    // One language row at the defaults' temperature, drawn at 2^14 evenly spaced uniforms: each
    // token takes its probability's share of the draws, to the spacing, plus the reference's FP64
    // rounding. Every draw reads the one row: a row stride of zero.
    let count = 1 << 14;
    let uniforms: Vec<f32> = (0..count)
        .map(|index| ((index as f64 + 0.5) / count as f64) as f32)
        .collect();
    let row = language(1, VOCABULARY, 5, 0.6).remove(0);

    for filters in [
        (20.0, 0.95, 0.0),
        (0.0, 0.9, 0.0),
        (50.0, 1.0, 0.0),
        (0.0, 1.0, 0.1),
    ] {
        let row: Vec<f32> = if filters == (0.0, 1.0, 0.1) {
            row.iter().map(|value| value * 0.6 / 1.5).collect()
        } else {
            row.clone()
        };
        let logits = bench.upload(&matrix(std::slice::from_ref(&row)));
        let parameters = bench.upload(&parameter_rows(&vec![filters; count]));
        let draws = bench.upload(&Tensor::from_slice(&uniforms, count, &Device::Cpu).unwrap());
        let (tokens, valid) = bench.run(|| {
            let every = logits.broadcast_as((count, VOCABULARY))?;
            nn::functional::sampling_from_logits(&every, &parameters, &draws)
        });
        let tokens = bench.download(&tokens).to_vec1::<u32>().unwrap();
        let valid = bench.download(&valid).to_vec1::<i32>().unwrap();
        assert!(valid.iter().all(|&flag| flag == 1), "{filters:?}");

        let mut shares = vec![0.0_f64; VOCABULARY];
        for token in tokens {
            shares[token as usize] += 1.0 / count as f64;
        }
        let wanted = reference(&row, filters);
        assert!(
            shares
                .iter()
                .zip(&wanted)
                .all(|(&share, &probability)| share == 0.0 || probability > 0.0),
            "{filters:?}: a token drawn outside the reference's support"
        );
        // A token of probability p takes floor(p · count) or one more of the evenly spaced
        // draws, so each share is within 1 / count of p.
        let support = wanted
            .iter()
            .filter(|&&probability| probability > 0.0)
            .count();
        let distance: f64 = 0.5
            * shares
                .iter()
                .zip(&wanted)
                .map(|(share, probability)| (share - probability).abs())
                .sum::<f64>();
        assert!(
            distance <= 0.5 * support as f64 / count as f64 + 1e-6,
            "{filters:?}: total variation {distance:.3e} from the reference over {support} \
             candidates and {count} draws"
        );
    }
}

/// The CPU tensor of `values` in `shape`.
fn host<T: tensor::WithDType>(values: &[T], shape: impl Into<nn::Shape>) -> Tensor {
    Tensor::from_slice(values, shape, &Device::Cpu).unwrap()
}

/// Two vectors equal bit for bit, NaNs included: what an exact selection or an exact sequence of
/// FP32 operations gives on either backend.
fn same_bits(got: &Tensor, expected: &Tensor) -> bool {
    let bits = |tensor: &Tensor| -> Vec<u32> {
        tensor
            .to_dtype(nn::DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    };
    bits(got) == bits(expected)
}

#[test]
fn the_shaping_adjusts_penalizes_and_scales_as_the_cpu_does() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    // Three rows over four slots of a vocabulary of 5000 (two blocks of a row): a row that adds
    // its slot's bias and bans by a mask, a row that only bans, and a padding row; two extra
    // tokens a row, -1 counting nothing.
    let (rows, slots, vocabulary) = (3, 4, 5000);
    let logits = language(rows, vocabulary, 21, 1.0);
    let mut stream = Stream(22);
    let counts: Vec<i32> = (0..slots * vocabulary)
        .map(|_| (stream.next() % 7) as i32 - 4)
        .map(|count| count.max(0))
        .collect();
    let bias: Vec<f32> = (0..slots * vocabulary)
        .map(|index| {
            if index % 13 == 0 {
                f32::NEG_INFINITY
            } else {
                (index % 5) as f32 * 0.25
            }
        })
        .collect();
    let words = vocabulary.div_ceil(32);
    let bans: Vec<u32> = (0..2 * words)
        .map(|_| stream.next() as u32 & 0x0101_0101)
        .collect();
    let mut parameters = Vec::new();
    for (temperature, repetition, frequency, presence) in [
        (0.7, 1.3, 0.2, 0.5),
        (0.0, 1.1, 0.0, 0.3),
        (1.0, 1.0, 0.0, 0.0),
    ] {
        let mut row = parameters_row(temperature);
        row[4] = repetition;
        row[5] = frequency;
        row[6] = presence;
        parameters.extend(row);
    }

    let inputs = [
        matrix(&logits),
        host(&counts, (slots, vocabulary)),
        host(&[2_u32, 0, u32::MAX], rows),
        host(&parameters, (rows, PARAMETER_COLUMNS)),
        host(&[7_u32, u32::MAX, 3, 3, u32::MAX, u32::MAX], (rows, 2)),
        host(&bias, (slots, vocabulary)),
        host(&[1_u32, 0, 0, 1, 1, u32::MAX], (rows, 2)),
        host(&bans, (2, words)),
    ];
    let shape = |inputs: &[Tensor]| {
        nn::functional::logits_shape(
            &inputs[0],
            &inputs[1],
            &inputs[2],
            &inputs[3],
            Some(&inputs[4]),
            &inputs[5],
            &inputs[6],
            &inputs[7],
        )
    };
    let expected = shape(&inputs).unwrap();

    let device: Vec<Tensor> = inputs.iter().map(|input| bench.upload(input)).collect();
    let shaped = bench.run(|| shape(&device));
    let shaped = bench.download(&shaped);

    // The padding row's logits are discarded; the others are shaped bit for bit.
    assert!(same_bits(
        &shaped.narrow(0, 0, 2).unwrap(),
        &expected.narrow(0, 0, 2).unwrap()
    ));
}

/// A row of request parameters at `temperature`, filtering nothing.
fn parameters_row(temperature: f32) -> [f32; PARAMETER_COLUMNS] {
    let mut row = parameters((0.0, 1.0, 0.0));
    row[0] = temperature;
    row
}

#[test]
fn the_selections_and_the_scores_match_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    // Rows of the served vocabulary and a narrow row, a tie at a row's largest logit, and a row
    // of no finite value, whose greedy choice is the row's width.
    for (rows, vocabulary) in [(4, VOCABULARY), (3, 100)] {
        let mut logits = language(rows, vocabulary, 31, 1.0);
        logits[0][3] = logits[0].iter().copied().fold(f32::MIN, f32::max);
        logits[rows - 1].fill(f32::NEG_INFINITY);
        let logits = matrix(&logits);
        let width = 50.min(vocabulary as u32);

        // The selections move values and ids, so they are exact; the log-softmax sums a row in
        // FP32 in another order than the CPU, a few ulps of its logarithm.
        let top_k = |logits: &Tensor, width: u32| -> nn::Result<(Tensor, Tensor)> {
            let (rows, cols) = logits.dims2()?;
            let kept = width as usize;
            if matches!(logits.device(), Device::Cpu) {
                let raw = logits.to_vec2::<f32>()?;
                let mut vals = Vec::with_capacity(rows * kept);
                let mut ids = Vec::with_capacity(rows * kept);
                for row in raw {
                    let mut order: Vec<usize> = (0..cols).collect();
                    order.sort_by(|a, b| row[*b].total_cmp(&row[*a]).then(a.cmp(b)));
                    for &tok in &order[..kept] {
                        vals.push(row[tok]);
                        ids.push(tok as u32);
                    }
                }
                return Ok((
                    Tensor::from_vec(vals, (rows, kept), &Device::Cpu)?,
                    Tensor::from_vec(ids, (rows, kept), &Device::Cpu)?,
                ));
            }
            let values = ops::empty((rows, kept), nn::DType::F32)?;
            let ids = ops::empty((rows, kept), nn::DType::U32)?;
            let scratch = ops::sampler::top_k_workspace(rows as u64, u64::from(width));
            let workspace = ops::empty((rows, scratch[1] as usize), nn::DType::I32)?;
            ops::call::<ops::sampler::TopK>(ops::sampler::TopKArgs {
                logits: ops::operand(logits)?,
                values: ops::operand(&values)?,
                ids: ops::operand(&ids.view(ops::sampler::INDEX)?)?,
                workspace: ops::operand(&workspace)?,
            })?;
            Ok((values, ids))
        };
        let select = |logits: &Tensor| -> nn::Result<[Tensor; 4]> {
            let (values, ids) = top_k(logits, width)?;
            let greedy = nn::functional::argmax(logits)?;
            Ok([values, ids, greedy, nn::functional::log_softmax(logits)?])
        };
        let expected = select(&logits).unwrap();
        let device = bench.upload(&logits);
        let got = bench.run(|| select(&device));
        let got = got.each_ref().map(|tensor| bench.download(tensor));

        for (index, name) in ["top-k values", "top-k ids", "argmax"]
            .into_iter()
            .enumerate()
        {
            assert!(
                same_bits(&got[index], &expected[index]),
                "{name} of {rows}x{vocabulary}"
            );
        }
        let finite = |tensor: &Tensor| tensor.narrow(0, 0, rows - 1).unwrap();
        let difference = support::max_difference(&finite(&got[3]), &finite(&expected[3]));
        assert!(
            difference <= 1e-4,
            "log-probabilities of {rows}x{vocabulary}: {difference}"
        );

        // The scores of the device's log-probabilities, on both backends: a gathered entry and
        // its rank, and the twenty largest entries of a row by the kernels' two selections.
        let logprobs = finite(&got[3]).contiguous().unwrap();
        let tokens: Vec<u32> = (0..rows as u32 - 1).map(|row| row * 7 + 3).collect();
        let tokens = host(&tokens, rows - 1);
        let score = |logprobs: &Tensor, tokens: &Tensor| -> nn::Result<[Tensor; 4]> {
            let (logprob, rank) = nn::functional::logprob_gather(logprobs, tokens)?;
            let (top, ids) = nn::functional::top_logprobs(logprobs, 20)?;
            Ok([logprob, rank, top, ids])
        };
        let expected = score(&logprobs, &tokens).unwrap();
        let (logprobs, tokens) = (bench.upload(&logprobs), bench.upload(&tokens));
        let got = bench.run(|| score(&logprobs, &tokens));
        let got = got.each_ref().map(|tensor| bench.download(tensor));
        for (index, name) in ["logprob", "rank", "top values", "top ids"]
            .into_iter()
            .enumerate()
        {
            assert!(
                same_bits(&got[index], &expected[index]),
                "{name} of {rows}x{vocabulary}"
            );
        }
    }
}
