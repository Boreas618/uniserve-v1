//! Pillow's 8-bit LANCZOS resize.
//!
//! Pillow builds one separable filter per axis (`precompute_coeffs`), stores
//! its weights as 22-bit fixed-point integers (`normalize_coeffs_8bpc`) and
//! applies it horizontally and then vertically, clipping each pass to 8 bits
//! (`_ImagingResampleHorizontal_8bpc`, `_ImagingResampleVertical_8bpc`). Both
//! passes clip through `clip8(v) = clamp(v >> 22)`, so the intermediate image
//! is 8 bits again and the two passes are not one float convolution. This
//! module keeps that structure: the same coefficient grid, the same
//! quantization of the weights, the same accumulation bias and the same clip.

use std::any::Any;
use std::collections::VecDeque;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::elements;
use crate::{Error, Result};

/// Fixed-point bits of a weight. Pillow's `PRECISION_BITS = 32 - 8 - 2`:
/// eight bits of result, two of overflow and sign, leaving 22.
const PRECISION_BITS: i32 = 22;

/// Half of a white pixel in the fixed-point domain: the rounding bias every
/// accumulation starts from (Pillow's `1 << (PRECISION_BITS - 1)`).
const ROUNDING_BIAS: i64 = 1 << (PRECISION_BITS - 1);

/// The radius at which Pillow's LANCZOS filter reaches zero.
const LANCZOS_SUPPORT: f64 = 3.0;

/// Pillow's LANCZOS kernel: `sinc(x) * sinc(x / 3)` on `[-3, 3)`, zero
/// outside.
fn lanczos_filter(x: f64) -> f64 {
    if !(-LANCZOS_SUPPORT..LANCZOS_SUPPORT).contains(&x) {
        return 0.0;
    }
    sinc(x) * sinc(x / LANCZOS_SUPPORT)
}

/// Pillow's `sinc_filter`.
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let scaled = x * std::f64::consts::PI;
    scaled.sin() / scaled
}

/// One axis of Pillow's separable filter: for each output position, the first
/// input position it reads and its fixed-point weights.
struct Filter {
    /// First input position of each output position.
    starts: Vec<usize>,
    /// Number of input positions each output position reads.
    counts: Vec<usize>,
    /// `outputs * width` weights, fixed point, row-major by output position.
    weights: Vec<i32>,
    /// The number of weights reserved per output position.
    width: usize,
}

/// Pillow's `precompute_coeffs` and `normalize_coeffs_8bpc` for the whole
/// image (`in0 = 0`, `in1 = input`).
///
/// # Errors
///
/// [`Error::Invalid`] when the filter bank exceeds what one resample may hold.
fn filter(input: usize, output: usize) -> Result<Filter> {
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = LANCZOS_SUPPORT * filter_scale;
    // The support of a downscale by `input / output` stays below `input`, so the cast is exact.
    let width = (support.ceil() as usize)
        .checked_mul(2)
        .and_then(|taps| taps.checked_add(1))
        .ok_or_else(|| Error::invalid("a LANCZOS filter's support overflows"))?;

    let mut starts = Vec::with_capacity(output);
    let mut counts = Vec::with_capacity(output);
    let mut weights = vec![0i32; elements::<i32>("a LANCZOS filter bank", &[output, width])?];
    let inverse_scale = 1.0 / filter_scale;
    let mut raw = Vec::with_capacity(width);
    for out in 0..output {
        let center = (out as f64 + 0.5) * scale;
        // Pillow rounds these bounds with a C cast to int, which truncates
        // toward zero before the clamp.
        let start = ((center - support + 0.5) as i64).max(0) as usize;
        let end = ((center + support + 0.5) as i64).min(input as i64) as usize;
        let count = end.saturating_sub(start);

        // Pillow stores the raw coefficients, divides them by their sum and
        // only then quantizes, so each weight is rounded exactly once.
        raw.clear();
        let mut total = 0.0;
        for index in 0..count {
            // The filter's support widens with the downscaling factor: the
            // reference scales the filter's argument, not its value.
            let weight = lanczos_filter(((index + start) as f64 - center + 0.5) * inverse_scale);
            raw.push(weight);
            total += weight;
        }
        if total != 0.0 {
            for weight in &mut raw {
                *weight /= total;
            }
        }
        for (index, weight) in raw.iter().enumerate() {
            weights[out * width + index] = quantize(*weight);
        }
        starts.push(start);
        counts.push(count);
    }
    Ok(Filter {
        starts,
        counts,
        weights,
        width,
    })
}

/// Pillow's fixed-point quantization: a C cast of `±0.5 + w << 22`, which
/// rounds halves away from zero.
fn quantize(weight: f64) -> i32 {
    let scaled = weight * f64::from(1 << PRECISION_BITS);
    if scaled < 0.0 {
        (scaled - 0.5) as i32
    } else {
        (scaled + 0.5) as i32
    }
}

/// Applies one axis' filter to 8-bit samples.
///
/// `horizontal` resamples each row of an `input.0`-wide image into
/// `output.0`; otherwise each column of an `input.1`-tall image into
/// `output.1`. `channels` samples are interleaved per position.
fn pass(
    filter: &Filter,
    source: &[u8],
    input: (usize, usize),
    output: (usize, usize),
    channels: usize,
    horizontal: bool,
) -> Vec<u8> {
    let (input_width, input_height) = input;
    let (output_width, output_height) = output;
    if horizontal {
        let mut out = vec![0u8; output_width * input_height * channels];
        over_rows(&mut out, output_width * channels, |row, out_row| {
            let source_row = &source[row * input_width * channels..][..input_width * channels];
            for column in 0..output_width {
                let start = filter.starts[column];
                let count = filter.counts[column];
                let weights = &filter.weights[column * filter.width..][..count];
                for channel in 0..channels {
                    let mut sum = ROUNDING_BIAS;
                    for (index, weight) in weights.iter().enumerate() {
                        let sample = source_row[(start + index) * channels + channel] as i64;
                        sum += sample * i64::from(*weight);
                    }
                    out_row[column * channels + channel] = clip8(sum);
                }
            }
        });
        out
    } else {
        let mut out = vec![0u8; output_height * output_width * channels];
        over_rows(&mut out, output_width * channels, |row, out_row| {
            let start = filter.starts[row];
            let count = filter.counts[row];
            let weights = &filter.weights[row * filter.width..][..count];
            for column in 0..output_width {
                for channel in 0..channels {
                    let mut sum = ROUNDING_BIAS;
                    for (index, weight) in weights.iter().enumerate() {
                        let sample = source
                            [(start + index) * input_width * channels + column * channels + channel]
                            as i64;
                        sum += sample * i64::from(*weight);
                    }
                    out_row[column * channels + channel] = clip8(sum);
                }
            }
        });
        out
    }
}

/// Minimum RGB24 output bytes before dispatching bands onto the global resample worker pool
/// (65,536 pixels * 3 bytes). Small images run inline to avoid synchronization overhead.
const PARALLEL_BYTES_THRESHOLD: usize = 65_536 * 3;

/// Shared synchronization state for one synchronous [`over_rows`] scatter/gather batch.
struct BatchState {
    remaining: AtomicUsize,
    done_lock: Mutex<()>,
    done_cvar: Condvar,
    panicked: Mutex<Option<Box<dyn Any + Send>>>,
}

impl BatchState {
    fn new(pending_jobs: usize) -> Self {
        Self {
            remaining: AtomicUsize::new(pending_jobs),
            done_lock: Mutex::new(()),
            done_cvar: Condvar::new(),
            panicked: Mutex::new(None),
        }
    }

    fn record_panic(&self, payload: Box<dyn Any + Send>) {
        let mut slot = self
            .panicked
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if slot.is_none() {
            *slot = Some(payload);
        }
    }

    fn complete_one(&self) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            // Acquire `done_lock` before notifying so a waiter that checked `remaining` under
            // `done_lock` cannot miss this wakeup.
            let _guard = self
                .done_lock
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            self.done_cvar.notify_all();
        }
    }

    fn wait_done(&self) {
        let mut guard = self
            .done_lock
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        while self.remaining.load(Ordering::Acquire) != 0 {
            guard = self
                .done_cvar
                .wait(guard)
                .unwrap_or_else(|poison| poison.into_inner());
        }
    }
}

/// One row-band task queued onto the global bounded [`ResamplePool`].
///
/// The raw pointers (`env`, `out_ptr`) borrow stack data owned by the calling [`over_rows`]
/// frame; [`BatchGuard`] guarantees that [`over_rows`] does not return or unwind until every
/// queued `RowJob` for its batch has finished executing and released those pointers.
struct RowJob {
    run: fn(*const (), usize, *mut u8, usize, usize),
    env: *const (),
    first_row: usize,
    out_ptr: *mut u8,
    out_len: usize,
    row_bytes: usize,
    batch: Arc<BatchState>,
}

// SAFETY: `RowJob` is only constructed for `F: Fn(usize, &mut [u8]) + Sync` (so sharing `env`
// across threads is sound) and each job owns a strictly disjoint `&mut [u8]` slice (`out_ptr`,
// `out_len`) partitioned by `chunks_mut`. `BatchGuard` keeps both borrows alive until all jobs
// complete.
unsafe impl Send for RowJob {}

impl RowJob {
    fn execute(self) {
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            (self.run)(
                self.env,
                self.first_row,
                self.out_ptr,
                self.out_len,
                self.row_bytes,
            );
        }));
        if let Err(payload) = result {
            self.batch.record_panic(payload);
        }
        self.batch.complete_one();
    }
}

/// Process-wide worker thread pool for LANCZOS row passes sized from host CPU parallelism,
/// spawning background worker threads lazily on demand up to `available_parallelism - 1`.
struct ResamplePool {
    /// Total parallelism (background workers + calling thread), derived from host CPUs.
    parallelism: usize,
    /// Number of background worker threads spawned so far (monotonically grows on demand).
    spawned: Mutex<usize>,
    queue: Mutex<VecDeque<RowJob>>,
    wake: Condvar,
}

impl ResamplePool {
    fn global() -> &'static Self {
        static POOL: OnceLock<ResamplePool> = OnceLock::new();
        POOL.get_or_init(Self::new)
    }

    fn new() -> Self {
        Self {
            parallelism: crate::limits::host_parallelism(),
            spawned: Mutex::new(0),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        }
    }

    fn ensure_workers(&'static self, needed_background: usize) {
        let target = needed_background.min(self.parallelism.saturating_sub(1));
        if target == 0 {
            return;
        }
        let mut spawned = self
            .spawned
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        while *spawned < target {
            let index = *spawned;
            if std::thread::Builder::new()
                .name(format!("hlse-media-resample-{index}"))
                .spawn(move || self.worker_loop())
                .is_err()
            {
                break;
            }
            *spawned += 1;
        }
    }

    fn worker_loop(&self) {
        loop {
            let job = {
                let mut queue = self
                    .queue
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                loop {
                    if let Some(job) = queue.pop_front() {
                        break job;
                    }
                    queue = self
                        .wake
                        .wait(queue)
                        .unwrap_or_else(|poison| poison.into_inner());
                }
            };
            job.execute();
        }
    }

    fn try_pop(&self) -> Option<RowJob> {
        self.queue
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .pop_front()
    }
}

/// Ensures every queued job referencing the caller's stack frame completes before [`over_rows`]
/// returns or unwinds.
struct BatchGuard {
    batch: Arc<BatchState>,
}

impl Drop for BatchGuard {
    fn drop(&mut self) {
        self.batch.wait_done();
    }
}

fn run_band<F: Fn(usize, &mut [u8]) + Sync>(
    env: *const (),
    first_row: usize,
    out_ptr: *mut u8,
    out_len: usize,
    row_bytes: usize,
) {
    // SAFETY: `env` points to the live `F` owned by `over_rows`, which stays pinned on the
    // caller's stack until `BatchGuard::drop` observes `remaining == 0`. `out_ptr..out_ptr+out_len`
    // is a unique disjoint band split from `out` via `chunks_mut`.
    let (work, band) = unsafe {
        (
            &*env.cast::<F>(),
            std::slice::from_raw_parts_mut(out_ptr, out_len),
        )
    };
    for (offset, bytes) in band.chunks_exact_mut(row_bytes).enumerate() {
        work(first_row + offset, bytes);
    }
}

/// Runs `work` over every row of `out`, sharing large images across the global bounded
/// [`ResamplePool`].
///
/// A reference image is enlarged on a request's critical path, and a row of a pass reads the source
/// and writes its own bytes alone, so the rows run side by side and change no byte.
fn over_rows<F: Fn(usize, &mut [u8]) + Sync>(out: &mut [u8], row_bytes: usize, work: F) {
    let rows = out.len() / row_bytes.max(1);
    let pool = ResamplePool::global();
    if rows <= 1 || out.len() < PARALLEL_BYTES_THRESHOLD || pool.parallelism <= 1 {
        for (row, bytes) in out.chunks_exact_mut(row_bytes).enumerate() {
            work(row, bytes);
        }
        return;
    }

    let workers = pool.parallelism.min(rows);
    pool.ensure_workers(workers.saturating_sub(1));
    let run = rows.div_ceil(workers).max(1);

    let mut bands = out.chunks_mut(run * row_bytes);
    let Some(first_band) = bands.next() else {
        return;
    };
    let tail_bands: Vec<(usize, *mut u8, usize)> = bands
        .enumerate()
        .map(|(index, slice)| ((index + 1) * run, slice.as_mut_ptr(), slice.len()))
        .collect();

    if tail_bands.is_empty() {
        for (row, bytes) in first_band.chunks_exact_mut(row_bytes).enumerate() {
            work(row, bytes);
        }
        return;
    }

    let batch = Arc::new(BatchState::new(tail_bands.len()));
    let guard = BatchGuard {
        batch: Arc::clone(&batch),
    };
    let env: *const () = (&raw const work).cast::<()>();
    {
        let mut queue = pool
            .queue
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        for (first_row, out_ptr, out_len) in tail_bands {
            queue.push_back(RowJob {
                run: run_band::<F>,
                env,
                first_row,
                out_ptr,
                out_len,
                row_bytes,
                batch: Arc::clone(&batch),
            });
        }
        pool.wake.notify_all();
    }

    // Execute the first band inline on the calling thread, then help drain queued jobs while
    // waiting for our remaining bands so concurrent callers never stall passively.
    for (row, bytes) in first_band.chunks_exact_mut(row_bytes).enumerate() {
        work(row, bytes);
    }
    while batch.remaining.load(Ordering::Acquire) != 0 {
        if let Some(job) = pool.try_pop() {
            job.execute();
        } else {
            batch.wait_done();
            break;
        }
    }

    drop(guard);
    if let Some(payload) = batch
        .panicked
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .take()
    {
        panic::resume_unwind(payload);
    }
}

/// Pillow's `clip8`: the fixed-point sum's integer part clamped to a byte.
///
/// The C code looks the arithmetic shift up in a table over `[-640, 639]`,
/// which is exactly the clamp.
fn clip8(sum: i64) -> u8 {
    (sum >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Resizes an RGB24 image exactly as Pillow's `Image.resize(size, LANCZOS)`
/// does.
///
/// The input is `height` rows of `width` RGB triples; the output is
/// `out_height` rows of `out_width` triples. A resize to the same size is a
/// copy, and an unchanged axis skips its pass, as in Pillow.
///
/// # Errors
///
/// Returns [`Error::Invalid`] when a dimension is zero, the input is not
/// `width * height * 3` bytes, or a raster or filter bank the resize holds
/// overflows or exceeds [`crate::limits::OUTPUT_BYTES`].
pub(super) fn lanczos_resize(
    source: &[u8],
    width: u32,
    height: u32,
    out_width: u32,
    out_height: u32,
) -> Result<Vec<u8>> {
    let (width, height, out_width, out_height) = (
        width as usize,
        height as usize,
        out_width as usize,
        out_height as usize,
    );
    if width == 0 || height == 0 || out_width == 0 || out_height == 0 {
        return Err(Error::Invalid(
            "an image raster must be positive".to_owned(),
        ));
    }
    let input = elements::<u8>("an RGB24 image", &[width, height, 3])?;
    if source.len() != input {
        return Err(Error::Invalid(format!(
            "an RGB24 image of {width}x{height} needs {input} bytes, {} were given",
            source.len()
        )));
    }
    if (width, height) == (out_width, out_height) {
        return Ok(source.to_vec());
    }
    // Both rasters the resize allocates: the horizontal pass's and the result.
    elements::<u8>("a resized RGB24 image", &[out_width, height, 3])?;
    elements::<u8>("a resized RGB24 image", &[out_width, out_height, 3])?;

    // Pillow resamples horizontally first and clips the intermediate image to
    // 8 bits before the vertical pass.
    let horizontal = if out_width != width {
        pass(
            &filter(width, out_width)?,
            source,
            (width, height),
            (out_width, height),
            3,
            true,
        )
    } else {
        source.to_vec()
    };
    if out_height != height {
        Ok(pass(
            &filter(height, out_height)?,
            &horizontal,
            (out_width, height),
            (out_width, out_height),
            3,
            false,
        ))
    } else {
        Ok(horizontal)
    }
}
