//! A controller of the parallel layout: the tensor and data parallel sizes chosen by how many
//! requests run and what each layout measured at as many.
//!
//! The best layout changes with concurrency: one wide tensor-parallel replica serves a few
//! requests fastest, several narrower replicas serve many with more throughput. The controller is
//! given the layouts it chooses among, each a tensor and a data parallel size, and the bounds that
//! divide the running requests into ranges.
//!
//! Every period it reads the median of the running requests over the last `window`
//! (`hlse_scheduler_running_requests`) and the output token rate over the last period
//! (`generation_tokens_total`, vLLM's counter, which every scheduler advances by the tokens its
//! steps commit, so the rate is the tokens generated within the period, running requests'
//! included). The layout that serves is the one whose sizes the options state; once it has
//! served for a whole `window`, the rate is averaged into its record for the range the running
//! requests fall in. When another layout's record in that range averages at
//! least `samples` values and exceeds the serving layout's by more than `margin`, the controller
//! returns that layout's sizes. Options of no listed layout are the operator's, and the controller
//! leaves them as they are.
//!
//! The records are the controller's soft state: a new instance starts measuring again. A change
//! of layout is an update whose engines start beside the serving ones.
//!
//! Register this controller in a deployment's `main` via [`register`].

use std::collections::BTreeMap;

use hlse::controller::Controller;
use hlse::options::Options;
use hlse::register;
use hlse::stats::stats;
use hlse::time::{Duration, secs};

/// The series of the deployment's running requests.
pub const RUNNING: &str = "hlse_scheduler_running_requests";

/// The counter of the deployment's generated tokens, advanced as the schedulers commit them.
pub const TOKENS: &str = "generation_tokens_total";

/// The layouts the controller chooses among and how it compares them: the controller's
/// parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Bounds {
    /// Each layout as its tensor parallel size and data parallel size.
    pub layouts: Vec<(u32, u32)>,
    /// The ascending bounds of the ranges of running requests: `[16.0, 64.0]` divides them into
    /// below 16, 16 to below 64, and 64 or more.
    pub running: Vec<f64>,
    /// The span the running requests are read over, and that a layout serves before its
    /// throughput counts.
    pub window: Duration,
    /// How much higher another layout's throughput must be, as a fraction of the serving
    /// layout's, for the controller to change to it.
    pub margin: f64,
    /// The values a record averages before it is compared.
    pub samples: u64,
    /// The weight of each new throughput in a record's moving average.
    pub weight: f64,
}

/// A moving average and how many values it took.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Record {
    mean: f64,
    samples: u64,
}

impl Record {
    /// Takes `value` into the average with weight `weight`; the first value is the average.
    fn update(&mut self, value: f64, weight: f64) {
        self.mean = match self.samples {
            0 => value,
            _ => self.mean + weight * (value - self.mean),
        };
        self.samples += 1;
    }
}

/// The controller and its records.
pub struct Layout {
    bounds: Bounds,
    /// The throughput each layout measured, by its index in `bounds.layouts` and the range.
    records: BTreeMap<(usize, usize), Record>,
    /// The layout that served at the last call and the call it was first seen serving at.
    serving: Option<(usize, u64)>,
    /// The calls made so far: the controller's clock, a period a call.
    calls: u64,
}

/// How often the controller reads, and the span its throughput is a rate over.
const PERIOD: Duration = secs(60);

impl Layout {
    /// The controller of `bounds`, with nothing measured.
    pub fn new(bounds: Bounds) -> Self {
        Self {
            bounds,
            records: BTreeMap::new(),
            serving: None,
            calls: 0,
        }
    }

    /// The record of layout `layout` in `range`, when it averages enough values to compare.
    fn record(&self, layout: usize, range: usize) -> Option<f64> {
        let record = self.records.get(&(layout, range))?;
        (record.samples >= self.bounds.samples).then_some(record.mean)
    }
}

/// Magic header and version tag for [`Layout`] checkpoint snapshots.
const CHECKPOINT_MAGIC: [u8; 4] = *b"LAYT";
const CHECKPOINT_VERSION: u8 = 1;

impl hlse::Checkpointable for Layout {
    fn save(&mut self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + 1 + 8 + 1 + 16 + 4 + self.records.len() * 32);
        out.extend_from_slice(&CHECKPOINT_MAGIC);
        out.push(CHECKPOINT_VERSION);
        out.extend_from_slice(&self.calls.to_le_bytes());
        match self.serving {
            Some((layout, since)) => {
                out.push(1);
                out.extend_from_slice(&(layout as u64).to_le_bytes());
                out.extend_from_slice(&since.to_le_bytes());
            }
            None => out.push(0),
        }
        out.extend_from_slice(&(self.records.len() as u32).to_le_bytes());
        for (&(layout, range), record) in &self.records {
            out.extend_from_slice(&(layout as u64).to_le_bytes());
            out.extend_from_slice(&(range as u64).to_le_bytes());
            out.extend_from_slice(&record.mean.to_bits().to_le_bytes());
            out.extend_from_slice(&record.samples.to_le_bytes());
        }
        out
    }

    fn restore(&mut self, state: Vec<u8>) {
        if state.len() < 18 || state[0..4] != CHECKPOINT_MAGIC || state[4] != CHECKPOINT_VERSION {
            return;
        }
        fn take<'a>(buf: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
            let (head, rest) = buf.split_at_checked(n)?;
            *buf = rest;
            Some(head)
        }
        fn take_u64(buf: &mut &[u8]) -> Option<u64> {
            take(buf, 8)?.try_into().ok().map(u64::from_le_bytes)
        }
        let mut cursor = &state[5..];
        let Some(calls) = take_u64(&mut cursor) else {
            return;
        };
        let Some(&[has_serving]) = take(&mut cursor, 1) else {
            return;
        };
        let serving = if has_serving == 1 {
            let (Some(layout), Some(since)) = (take_u64(&mut cursor), take_u64(&mut cursor)) else {
                return;
            };
            let Ok(layout) = usize::try_from(layout) else {
                return;
            };
            Some((layout, since))
        } else {
            None
        };
        let Some(count_bytes) = take(&mut cursor, 4) else {
            return;
        };
        let Ok(count) = count_bytes.try_into().map(u32::from_le_bytes) else {
            return;
        };
        let mut records = BTreeMap::new();
        for _ in 0..count {
            let (Some(layout), Some(range), Some(mean_bits), Some(samples)) = (
                take_u64(&mut cursor),
                take_u64(&mut cursor),
                take_u64(&mut cursor),
                take_u64(&mut cursor),
            ) else {
                return;
            };
            let (Ok(layout), Ok(range)) = (usize::try_from(layout), usize::try_from(range)) else {
                return;
            };
            records.insert(
                (layout, range),
                Record {
                    mean: f64::from_bits(mean_bits),
                    samples,
                },
            );
        }
        if !cursor.is_empty() {
            return;
        }
        self.calls = calls;
        self.serving = serving;
        self.records = records;
    }
}

impl Controller for Layout {
    fn period(&self) -> Duration {
        PERIOD
    }

    fn tune(&mut self, options: &Options) -> Option<Options> {
        self.calls += 1;

        let sizes = (options.tensor_parallel_size, options.data_parallel_size);
        let current = self
            .bounds
            .layouts
            .iter()
            .position(|layout| *layout == sizes);
        if self.serving.map(|(layout, _)| layout) != current {
            self.serving = current.map(|layout| (layout, self.calls));
        }
        let (serving, since) = self.serving?;

        // The range the running requests fall in; with nothing measured there is none.
        let running = stats(RUNNING).window(self.bounds.window).p50();
        if !running.is_finite() {
            return None;
        }
        let range = self
            .bounds
            .running
            .partition_point(|&bound| bound <= running);

        // The throughput counts once the whole window of running requests was this layout's.
        let served = Duration::from_secs(PERIOD.as_secs() * (self.calls - since));
        if served >= self.bounds.window {
            let throughput = stats(TOKENS).window(PERIOD).rate();
            if throughput.is_finite() {
                let weight = self.bounds.weight;
                self.records
                    .entry((serving, range))
                    .or_default()
                    .update(throughput, weight);
            }
        }

        let own = self.record(serving, range)?;
        let (best, measured) = (0..self.bounds.layouts.len())
            .filter(|&layout| layout != serving)
            .filter_map(|layout| Some((layout, self.record(layout, range)?)))
            .max_by(|(_, a), (_, b)| a.total_cmp(b))?;
        if measured <= own * (1.0 + self.bounds.margin) {
            return None;
        }

        let (tensor_parallel_size, data_parallel_size) = self.bounds.layouts[best];
        Some(Options {
            tensor_parallel_size,
            data_parallel_size,
            ..options.clone()
        })
    }
}

/// Registers the controller `layout` with `bounds`.
pub fn register(bounds: Bounds) {
    register::policy::controller("layout", Layout::new(bounds));
}

#[cfg(test)]
mod tests {
    use hlse_testing::Base;

    use super::*;

    fn bounds() -> Bounds {
        Bounds {
            layouts: vec![(2, 1), (1, 2)],
            running: vec![16.0],
            window: secs(60),
            margin: 0.05,
            samples: 1,
            weight: 0.5,
        }
    }

    /// The layout that measured more at the running requests' range is proposed once both have
    /// a record there; options of no listed layout are left alone.
    #[test]
    fn the_layout_that_measured_more_is_proposed() {
        let mut base = Base::default();
        let mut layout = Layout::new(bounds());
        base.series(RUNNING, 32.0);

        // TP2 serves and measures 100 tokens/s at 16 or more running requests.
        base.options_mut().tensor_parallel_size = 2;
        base.series(TOKENS, 100.0);
        let options = base.options_mut().clone();
        assert_eq!(base.run(|| layout.tune(&options)), None);
        assert_eq!(base.run(|| layout.tune(&options)), None);

        // DP2 serves and measures 150 tokens/s there: TP2 measured less, so nothing changes...
        base.options_mut().tensor_parallel_size = 1;
        base.options_mut().data_parallel_size = 2;
        base.series(TOKENS, 150.0);
        let options = base.options_mut().clone();
        assert_eq!(base.run(|| layout.tune(&options)), None);
        assert_eq!(base.run(|| layout.tune(&options)), None);

        // ...and once TP2 serves again, DP2's record is higher: DP2 is proposed.
        base.options_mut().tensor_parallel_size = 2;
        base.options_mut().data_parallel_size = 1;
        let options = base.options_mut().clone();
        let proposed = base
            .run(|| layout.tune(&options))
            .map(|next| (next.tensor_parallel_size, next.data_parallel_size));
        assert_eq!(proposed, Some((1, 2)));

        // Options of no listed layout are the operator's.
        base.options_mut().tensor_parallel_size = 4;
        let options = base.options_mut().clone();
        assert_eq!(base.run(|| layout.tune(&options)), None);
    }

    #[test]
    fn layout_checkpoint_roundtrip_preserves_records_serving_and_calls() {
        use hlse::Checkpointable;

        let mut layout = Layout::new(bounds());
        layout.calls = 12;
        layout.serving = Some((1, 5));
        layout.records.insert(
            (0, 2),
            Record {
                mean: 123.5,
                samples: 4,
            },
        );
        let snap = layout.save();

        let mut restored = Layout::new(bounds());
        restored.restore(snap);
        assert_eq!(restored.calls, 12);
        assert_eq!(restored.serving, Some((1, 5)));
        assert_eq!(
            restored.records.get(&(0, 2)),
            Some(&Record {
                mean: 123.5,
                samples: 4,
            })
        );
    }
}
