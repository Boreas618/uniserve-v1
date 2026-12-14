//! The division of a manifest's blocks among the sources that hold them, so that the copies
//! finish earliest.
//!
//! # Model
//!
//! A copy crosses one link, from the storage it reads to the storage it writes ([`Pair`]). Four
//! kinds of resource bound how fast the copies of a manifest run together, each carrying its
//! bytes at a measured rate:
//!
//! - a link carries every copy over it at its bandwidth ([`Rates::links`]);
//! - an end with a stated egress carries every copy leaving it for other storage at that rate
//!   ([`Rates::egress`]), and one with a stated ingress every copy entering it from other storage
//!   ([`Rates::ingress`]): the links of a GPU on a switched fabric share its ports, so a GPU
//!   sending to three peers at once sends at its egress, not three links' worth;
//! - an end with a stated duplex carries its leaving and entering copies together at that rate
//!   ([`Rates::duplex`]): a GPU that sends and receives at once moves less than its egress and
//!   ingress added;
//! - a pool carries every copy over any of its links at its rate ([`Rates::pools`]): links of
//!   several ends that cross one shared interconnect, which the host's NUMA topology names and
//!   its calibration measures (such as a host NUMA node bus shared across both directions of
//!   attached GPUs' host-storage transfers);
//! - and an end that states its egress, ingress and duplex shares its duplex evenly between
//!   its directions while both run ([`Rates::phases`]): each runs at half the duplex (or its own
//!   rate, if less) until the shorter ends, and the longer then at its own rate, so no division
//!   of the duplex is the LP's to choose.
//!
//! The copies finish after the longest of the resources' times, bytes over rate: the makespan.
//! A copy within one storage (a GPU to itself) crosses its own link and no end.
//!
//! A link is a copy thread of the Transfer Server, which runs its copies one chunk after
//! another on one stream. A pitched copy of short rows holds it longer than its bytes at the
//! link's bandwidth: each row is a descriptor of the copy engine's, so rows of `w` bytes move at
//! the share `e(w)` of the link's rate the host's calibration timed ([`Rates::rows`]). A copy's
//! *held* bytes are its bytes over that share: a link carries its held bytes at its bandwidth,
//! while the ends and pools it crosses carry its bytes, which is what crosses their ports.
//!
//! # Problem
//!
//! Every block is a [`Demand`]: bytes that may cross any of the links of the sources that hold
//! it. Blocks split at row granularity, so a demand may be divided among its links in any
//! proportions: minimizing the makespan `T` is the linear program
//!
//! ```text
//! minimize T  subject to  Σ_p x[k][p] = bytes[k]                     for each demand k
//!                         Σ_k h[k][p] · x[k][p] ≤ rate[p] · T         for each link p
//!                         Σ_{p leaving e} Σ_k x[k][p] ≤ egress[e] · T  for each end e
//!                         Σ_{p entering e} Σ_k x[k][p] ≤ ingress[e] · T
//!                         Σ_{p leaving or entering e} Σ_k x[k][p] ≤ duplex[e] · T
//!                         Σ_{p in q} Σ_k x[k][p] ≤ rate[q] · T         for each pool q
//!                         phases(in[e], out[e]) ≤ T                    for each end e
//!                         x ≥ 0, T ≥ 0
//! ```
//!
//! with `h[k][p] ≥ 1` the held bytes per byte of demand `k` over link `p`: one for contiguous
//! copies, `1 / e(w)` for rows of `w` bytes.
//!
//! The phases of an end that sends `O` and receives `I` bytes take, with `i` and `o` the rates of
//! its directions while both run and `In` and `Eg` alone, `O/o + (I − O·i/o)/In` when the
//! sending ends first (`O/o ≤ I/i`) and `I/i + (O − I·o/i)/Eg` otherwise. Both are linear, they
//! agree where the directions end together, and each is the larger on its own side exactly
//! when `i/In + o/Eg ≥ 1`: the time is then the larger of the two, so two
//! rows state it with no choice of side. Were a host's rates below that, the larger of the two
//! would overstate the time on each side: a conservative bound, no longer the optimum.
//!
//! # Solution
//!
//! Without the duplex rows the program is a network flow, but a copy between two GPUs counts in
//! the duplex of both, so the duplex rows of three or more GPUs form the incidence matrix of a
//! graph that is not bipartite, which no flow network states. The program is solved as it
//! stands, by the simplex method ([`super::program`]), whose optimum is exact but for floating
//! point. Its size does not grow with the blocks: the caller merges the blocks of one set of
//! links into one demand (`compute::Draft::choose_sources`), so the program has a row per demand,
//! link and stated end rate and a column per demand's link, bounded by the target storages and
//! the sets of links their blocks may take, never by the blocks' number. Numbers are scaled to
//! order one: each demand's variables are dimensionless fractions in `[0, 1]`
//! (`Σ_p y[k][p] = 1`), time is scaled by the makespan of reading each demand whole over its
//! fastest link (which the optimum does not exceed), and every resource constraint is normalized
//! to units of that makespan (`T` coefficient `-1`).
//!
//! Many divisions often meet the least makespan, which only the bottleneck fixes: the solve then
//! takes, among them, the one of least busy time in all (each share's bytes over the rate of
//! every resource it crosses, summed), a second program with the makespan bounded by the
//! first's optimum. A block a GPU holds itself is then copied within the GPU rather than from a
//! peer whenever the bottleneck allows, and no bytes cross links the makespan does not need.
//!
//! The caller divides each demand's share of a link among its blocks, cutting a block at the
//! row where a share ends: the rounding to whole rows moves less than a row per share.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::program::{Program, Relation};
use super::{Error, Result};
use crate::transfer::{LinkClass, LinkEnd, RowBandwidth};

/// A link, from the storage a copy reads to the storage it writes.
pub(super) type Pair = (LinkEnd, LinkEnd);

/// How far past the least makespan (relatively, and in the program's unit of time) the second
/// solve may go: the first solve's rounding, which a bound of exactly the least would make
/// infeasible.
const SLACK: f64 = 1e-7;

/// What a manifest's copies move over one link: their bytes, and their held bytes, the bytes
/// the link carries in the time the copies hold it (module documentation).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Load {
    pub(super) bytes: u64,
    pub(super) held: f64,
}

impl Load {
    /// The load of `bytes` copied as `rows` rows of `width` bytes each over `pair`.
    pub(super) fn of(rates: &Rates, pair: &Pair, width: u64, rows: u64) -> Self {
        let bytes = width * rows;
        let share = if rows > 1 {
            rates.efficiency(pair, width)
        } else {
            1.0
        };
        Self {
            bytes,
            held: bytes as f64 / share,
        }
    }

    pub(super) fn add(&mut self, other: Self) {
        self.bytes += other.bytes;
        self.held += other.held;
    }

    /// Held bytes per byte: at least one.
    pub(super) fn ratio(&self) -> f64 {
        if self.bytes == 0 {
            1.0
        } else {
            (self.held / self.bytes as f64).max(1.0)
        }
    }
}

/// The measured rates a manifest's copies run at, in bytes per second.
pub(super) struct Rates {
    /// Each measured link's bandwidth.
    pub(super) links: HashMap<Pair, f64>,
    /// Each end's egress: bytes per second leaving it for other storage, over all its links.
    pub(super) egress: HashMap<LinkEnd, f64>,
    /// Each end's ingress: bytes per second entering it from other storage, over all its links.
    pub(super) ingress: HashMap<LinkEnd, f64>,
    /// Each end's duplex: bytes per second leaving and entering it together.
    pub(super) duplex: HashMap<LinkEnd, f64>,
    /// Each pool's links and its rate: bytes per second over all of them together.
    pub(super) pools: Vec<(BTreeSet<Pair>, f64)>,
    /// The rates of pitched copies on each class of links, by row width.
    pub(super) rows: HashMap<LinkClass, RowBandwidth>,
}

/// Bytes a block (or several blocks of the same links) may move over any of `pairs`: the links
/// from the sources that hold it to the storage it is written to, each with the held bytes per
/// byte of the block's copies over it (`held`, at least one; module documentation).
pub(super) struct Demand {
    pub(super) bytes: f64,
    pub(super) pairs: Vec<Pair>,
    pub(super) held: Vec<f64>,
}

impl Rates {
    /// The bandwidth of `pair`; fails when it is not measured, since a manifest copies over
    /// measured links only.
    pub(super) fn link(&self, pair: &Pair) -> Result<f64> {
        let bandwidth = self.links.get(pair).copied().unwrap_or(0.0);
        if bandwidth > 0.0 {
            Ok(bandwidth)
        } else {
            Err(Error::Manifest(format!(
                "no bandwidth is measured from {:?} to {:?}",
                pair.0, pair.1
            )))
        }
    }

    /// The share of `pair`'s bandwidth a pitched copy of rows of `width` bytes reaches: one for
    /// a class of links no row rates are stated for.
    pub(super) fn efficiency(&self, pair: &Pair, width: u64) -> f64 {
        LinkClass::of(&pair.0, &pair.1)
            .and_then(|class| self.rows.get(&class))
            .map_or(1.0, |rows| rows.efficiency(width))
    }

    /// The two linear bounds of the time an end takes to send and receive at once, as
    /// coefficients per entering and per leaving byte of seconds (module documentation): `None`
    /// for an end that does not state its egress, ingress and duplex.
    pub(super) fn phases(&self, end: &LinkEnd) -> Option<[(f64, f64); 2]> {
        let (&egress, &ingress, &duplex) = (
            self.egress.get(end)?,
            self.ingress.get(end)?,
            self.duplex.get(end)?,
        );
        let (inward, outward) = (ingress.min(duplex / 2.0), egress.min(duplex / 2.0));
        Some([
            // The sending ends first.
            (1.0 / ingress, (1.0 - inward / ingress) / outward),
            // The receiving ends first.
            ((1.0 - outward / egress) / inward, 1.0 / egress),
        ])
    }

    /// The makespan of `loads` by link: the longest of each link's held bytes over its
    /// bandwidth, each end's bytes leaving, entering, and leaving and entering it over its
    /// egress, ingress and duplex, and each pool's bytes over its rate.
    pub(super) fn makespan(&self, loads: &BTreeMap<Pair, Load>) -> Result<f64> {
        let mut leaving: BTreeMap<&LinkEnd, u64> = BTreeMap::new();
        let mut entering: BTreeMap<&LinkEnd, u64> = BTreeMap::new();
        let mut makespan = 0.0_f64;
        for (pair, load) in loads {
            let bytes = load.bytes;
            makespan = makespan.max(load.held / self.link(pair)?);
            if pair.0 != pair.1 {
                *leaving.entry(&pair.0).or_default() += bytes;
                *entering.entry(&pair.1).or_default() += bytes;
            }
        }
        let ends: BTreeSet<&LinkEnd> = leaving.keys().chain(entering.keys()).copied().collect();
        for end in ends {
            let out = leaving.get(end).copied().unwrap_or(0) as f64;
            let into = entering.get(end).copied().unwrap_or(0) as f64;
            for (rate, bytes) in [
                (self.egress.get(end), out),
                (self.ingress.get(end), into),
                (self.duplex.get(end), out + into),
            ] {
                if let Some(rate) = rate {
                    makespan = makespan.max(bytes / rate);
                }
            }
            for (per_in, per_out) in self.phases(end).into_iter().flatten() {
                makespan = makespan.max(into * per_in + out * per_out);
            }
        }
        for (links, rate) in &self.pools {
            let bytes: u64 = links
                .iter()
                .filter_map(|pair| loads.get(pair))
                .map(|load| load.bytes)
                .sum();
            makespan = makespan.max(bytes as f64 / rate);
        }
        Ok(makespan)
    }

    /// The division of `demands` among their links of the least makespan: for each demand, the
    /// bytes of it each of its pairs carries, in the order of its pairs; and that least makespan
    /// in seconds, which no division of the demands over the measured links, ends and pools
    /// undercuts. Fails when a pair of a demand is not measured.
    pub(super) fn divide(&self, demands: &[Demand]) -> Result<(Vec<Vec<f64>>, f64)> {
        let mut loads: BTreeMap<Pair, Load> = BTreeMap::new();
        for demand in demands {
            // Each demand whole over its fastest link: a makespan the optimum does not exceed,
            // the unit of time the program is scaled by.
            let mut fastest: Option<(f64, &Pair, f64)> = None;
            for (pair, &held) in demand.pairs.iter().zip(&demand.held) {
                let rate = self.link(pair)? / held;
                if fastest.is_none_or(|(best, ..)| rate > best) {
                    fastest = Some((rate, pair, held));
                }
            }
            let Some((_, pair, held)) = fastest else {
                return Err(Error::Manifest("a block has no source".into()));
            };
            let bytes = demand.bytes.ceil();
            loads.entry(pair.clone()).or_default().add(Load {
                bytes: bytes as u64,
                held: bytes * held,
            });
        }
        let time = self.makespan(&loads)?;
        let any_bytes = demands.iter().any(|demand| demand.bytes > 0.0);
        if time <= 0.0 || !any_bytes {
            let none = demands
                .iter()
                .map(|demand| vec![0.0; demand.pairs.len()])
                .collect();
            return Ok((none, 0.0));
        }

        // Dimensionless formulation: each positive demand `k` uses fraction variables
        // `y[k][p] = x[k][p] / demand.bytes ∈ [0, 1]` summing to 1, and every resource row is
        // normalized to units of `time` (coefficient `-1.0` on `makespan`), keeping all demand
        // equations and resource inequalities on one uniform scale regardless of byte span.
        let mut program = Program::new();
        let makespan = program.variable();
        let mut shares: Vec<Option<Vec<usize>>> = Vec::with_capacity(demands.len());
        let mut column_bytes: Vec<f64> = vec![0.0];
        // Each pair's columns, with the effective held bytes (`held * demand.bytes`) per unit
        // fraction over the pair's link.
        let mut on_pair: BTreeMap<&Pair, Vec<(usize, f64)>> = BTreeMap::new();
        for demand in demands {
            if demand.bytes <= 0.0 {
                shares.push(None);
                continue;
            }
            let columns: Vec<usize> = demand
                .pairs
                .iter()
                .map(|_| {
                    let col = program.variable();
                    column_bytes.push(demand.bytes);
                    col
                })
                .collect();
            program.row(
                columns.iter().map(|&column| (column, 1.0)).collect(),
                Relation::Equal,
                1.0,
            );
            for ((pair, &column), &held) in demand.pairs.iter().zip(&columns).zip(&demand.held) {
                on_pair
                    .entry(pair)
                    .or_default()
                    .push((column, held * demand.bytes));
            }
            shares.push(Some(columns));
        }

        // Each resource: the shares crossing it weighted by their bytes (held bytes on a link,
        // transferred bytes on an end or pool), divided by `rate * time` so every resource row has
        // `-1.0` on `makespan`.
        let mut resources: Vec<(Vec<(usize, f64)>, f64)> = Vec::new();
        let mut leaving: BTreeMap<&LinkEnd, Vec<(usize, f64)>> = BTreeMap::new();
        let mut entering: BTreeMap<&LinkEnd, Vec<(usize, f64)>> = BTreeMap::new();
        for (pair, columns) in &on_pair {
            resources.push((columns.clone(), self.link(pair)?));
            if pair.0 != pair.1 {
                for &(column, _) in columns {
                    let bytes = column_bytes[column];
                    leaving.entry(&pair.0).or_default().push((column, bytes));
                    entering.entry(&pair.1).or_default().push((column, bytes));
                }
            }
        }
        for (links, rate) in &self.pools {
            let columns: Vec<(usize, f64)> = links
                .iter()
                .filter_map(|pair| on_pair.get(pair))
                .flatten()
                .map(|&(column, _)| (column, column_bytes[column]))
                .collect();
            resources.push((columns, *rate));
        }
        let ends: BTreeSet<&LinkEnd> = leaving.keys().chain(entering.keys()).copied().collect();
        for end in ends {
            let out = leaving.get(end).cloned().unwrap_or_default();
            let into = entering.get(end).cloned().unwrap_or_default();
            if let Some(&rate) = self.egress.get(end) {
                resources.push((out.clone(), rate));
            }
            if let Some(&rate) = self.ingress.get(end) {
                resources.push((into.clone(), rate));
            }
            if let Some(&rate) = self.duplex.get(end) {
                resources.push((out.into_iter().chain(into).collect(), rate));
            }
        }
        // Each share's busy time (in units of `time`): the time it occupies every resource it
        // crosses.
        let mut busy: BTreeMap<usize, f64> = BTreeMap::new();
        let ends: BTreeSet<&LinkEnd> = leaving.keys().chain(entering.keys()).copied().collect();
        for end in ends {
            let Some(bounds) = self.phases(end) else {
                continue;
            };
            let into = entering.get(end).cloned().unwrap_or_default();
            let out = leaving.get(end).cloned().unwrap_or_default();
            for (per_in, per_out) in bounds {
                let mut terms: Vec<(usize, f64)> = Vec::new();
                for (columns, per_byte) in [(&into, per_in), (&out, per_out)] {
                    for &(column, bytes) in columns {
                        let coefficient = per_byte * bytes / time;
                        terms.push((column, coefficient));
                        *busy.entry(column).or_default() += coefficient;
                    }
                }
                terms.push((makespan, -1.0));
                program.row(terms, Relation::AtMost, 0.0);
            }
        }
        for (columns, rate) in resources {
            if columns.is_empty() {
                continue;
            }
            let mut terms: Vec<(usize, f64)> = Vec::with_capacity(columns.len() + 1);
            for (column, eff_bytes) in columns {
                // Compute `(eff_bytes / rate) / time` rather than `eff_bytes / (rate * time)` so
                // a bottleneck matching `time = eff_bytes / rate` evaluates to exact `1.0`.
                let coefficient = (eff_bytes / rate) / time;
                terms.push((column, coefficient));
                *busy.entry(column).or_default() += coefficient;
            }
            terms.push((makespan, -1.0));
            program.row(terms, Relation::AtMost, 0.0);
        }

        // The least makespan first; then, among the divisions that meet it, the one that keeps
        // the resources busy the least time in all: many divisions often meet the bottleneck's
        // makespan, and the others would move bytes over links no bottleneck needed (a block
        // a GPU holds itself copied from a peer), which only contends with serving.
        let least = program.minimize(&[(makespan, 1.0)])?[makespan];
        program.row(
            vec![(makespan, 1.0)],
            Relation::AtMost,
            least * (1.0 + SLACK) + SLACK,
        );
        let objective: Vec<(usize, f64)> = busy.into_iter().collect();
        let values = program.minimize(&objective)?;
        let divided = demands
            .iter()
            .zip(shares)
            .map(|(demand, columns)| match columns {
                Some(columns) => columns
                    .into_iter()
                    .map(|column| values[column] * demand.bytes)
                    .collect(),
                None => vec![0.0; demand.pairs.len()],
            })
            .collect();
        // The makespan variable counts units of `time` seconds.
        Ok((divided, least * time))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a 4-GPU + host GB200 calibration matching the live two-host `h2` (`qwen3-8-4`)
    /// measurements, including `host` with `duplex < min(egress, ingress)`, 2 NUMA `host_node`
    /// pools, 4 `host_port` pools, and asymmetric per-link bandwidths.
    fn gb200_rates() -> (Rates, [LinkEnd; 4]) {
        let gpus: [LinkEnd; 4] = std::array::from_fn(|i| LinkEnd::Device {
            gpu: [i as u8 + 1; 16],
        });
        let mut links = HashMap::new();
        links.insert((LinkEnd::Host, LinkEnd::Host), 26_207_844_184.0);
        let h2d = [
            210_965_828_895.0,
            211_120_000_000.0,
            210_800_000_000.0,
            211_050_000_000.0,
        ];
        let d2h = [
            193_235_045_915.0,
            193_150_000_000.0,
            193_400_000_000.0,
            193_199_159_514.0,
        ];
        for (i, g) in gpus.iter().enumerate() {
            links.insert((g.clone(), g.clone()), 3_392_800_356_082.0);
            links.insert((LinkEnd::Host, g.clone()), h2d[i]);
            links.insert((g.clone(), LinkEnd::Host), d2h[i]);
            for (j, peer) in gpus.iter().enumerate() {
                if i != j {
                    links.insert(
                        (g.clone(), peer.clone()),
                        823_500_000_000.0 + ((i * 4 + j) as f64) * 31_000_000.0,
                    );
                }
            }
        }

        let mut egress = HashMap::new();
        let mut ingress = HashMap::new();
        let mut duplex = HashMap::new();
        egress.insert(LinkEnd::Host, 674_197_099_680.0);
        ingress.insert(LinkEnd::Host, 723_074_945_739.0);
        duplex.insert(LinkEnd::Host, 654_693_880_828.0);
        for (i, g) in gpus.iter().enumerate() {
            egress.insert(g.clone(), 832_169_381_896.0 + (i as f64) * 600_000_000.0);
            ingress.insert(g.clone(), 822_704_809_318.0 - (i as f64) * 200_000_000.0);
            duplex.insert(g.clone(), 1_481_441_983_788.0 - (i as f64) * 400_000_000.0);
        }

        let mut pools = Vec::new();
        for (pair_gpus, rate) in [
            ([&gpus[0], &gpus[1]], 325_841_425_465.0),
            ([&gpus[2], &gpus[3]], 325_869_600_406.0),
        ] {
            let mut set = BTreeSet::new();
            for g in pair_gpus {
                set.insert((LinkEnd::Host, g.clone()));
                set.insert((g.clone(), LinkEnd::Host));
            }
            pools.push((set, rate));
        }
        for (g, rate) in gpus.iter().zip([
            277_556_494_228.0,
            281_786_466_405.0,
            279_962_354_566.0,
            284_572_613_525.0,
        ]) {
            let mut set = BTreeSet::new();
            set.insert((LinkEnd::Host, g.clone()));
            set.insert((g.clone(), LinkEnd::Host));
            pools.push((set, rate));
        }

        (
            Rates {
                links,
                egress,
                ingress,
                duplex,
                pools,
                rows: HashMap::new(),
            },
            gpus,
        )
    }

    /// Regression (`h2` `placed_by_its_weights[qwen3-8-4]`): verifies `Rates::divide` solves
    /// across wide demand scales (`64 B .. 100 GiB`), pitched `within` copies (`held = 762.3`),
    /// host `duplex < min(egress, ingress)`, pools, and zero-byte demands without spurious
    /// infeasibility, and matches the LP makespan bound.
    #[test]
    fn divide_stays_feasible_and_optimal_on_gb200_rates_across_wide_scales() {
        let (rates, gpus) = gb200_rates();
        let sources = [
            gpus[0].clone(),
            gpus[1].clone(),
            gpus[2].clone(),
            gpus[3].clone(),
            LinkEnd::Host,
        ];

        // Deterministic LCG covering 200 multi-class, multi-scale, pitched demand instances.
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            seed
        };

        let held_choices = [1.0, 1.2, 2.0, 10.0, 129.0, 762.3];
        for case in 0..200 {
            let mut demands = Vec::new();
            // Include one explicit zero-byte demand on every 20th case.
            if case % 20 == 0 {
                demands.push(Demand {
                    bytes: 0.0,
                    pairs: vec![(gpus[0].clone(), gpus[1].clone())],
                    held: vec![1.0],
                });
            }
            let fixed_count = 1 + (next_u64() as usize % 8);
            for _ in 0..fixed_count {
                let s = sources[next_u64() as usize % sources.len()].clone();
                let t = gpus[next_u64() as usize % gpus.len()].clone();
                let exp = 1.8 + ((next_u64() % 10_000) as f64 / 10_000.0) * 9.2;
                let bytes = 10.0_f64.powf(exp).round();
                let held = held_choices[next_u64() as usize % held_choices.len()];
                demands.push(Demand {
                    bytes,
                    pairs: vec![(s, t)],
                    held: vec![held],
                });
            }
            let div_count = 1 + (next_u64() as usize % 6);
            for _ in 0..div_count {
                let t = gpus[next_u64() as usize % gpus.len()].clone();
                let k = 2 + (next_u64() as usize % 4);
                let mut pairs = Vec::with_capacity(k);
                let mut held = Vec::with_capacity(k);
                for offset in 0..k {
                    let s = sources[(case + offset) % sources.len()].clone();
                    let h = if s == t {
                        held_choices[next_u64() as usize % held_choices.len()]
                    } else {
                        [1.0, 1.2, 1.9][next_u64() as usize % 3]
                    };
                    pairs.push((s, t.clone()));
                    held.push(h);
                }
                let exp = 1.8 + ((next_u64() % 10_000) as f64 / 10_000.0) * 9.2;
                let bytes = 10.0_f64.powf(exp).round();
                demands.push(Demand { bytes, pairs, held });
            }

            let (division, bound) = rates
                .divide(&demands)
                .unwrap_or_else(|error| panic!("case {case} failed: {error}"));
            assert_eq!(division.len(), demands.len());
            let mut loads: BTreeMap<Pair, Load> = BTreeMap::new();
            for (demand, shares) in demands.iter().zip(&division) {
                assert_eq!(shares.len(), demand.pairs.len());
                let sum: f64 = shares.iter().sum();
                assert!(
                    (sum - demand.bytes).abs() <= 1e-6 * demand.bytes.max(1.0),
                    "case {case}: sum={sum} != bytes={}",
                    demand.bytes
                );
                for ((pair, &share), &h) in demand.pairs.iter().zip(shares).zip(&demand.held) {
                    assert!(share >= 0.0, "case {case}: negative share {share}");
                    loads.entry(pair.clone()).or_default().add(Load {
                        bytes: share.round() as u64,
                        held: share * h,
                    });
                }
            }
            let actual = rates.makespan(&loads).expect("makespan");
            assert!(
                actual <= bound * (1.0 + 1e-4) + 1e-9,
                "case {case}: actual makespan {actual} exceeded LP bound {bound}"
            );
        }
    }
}
