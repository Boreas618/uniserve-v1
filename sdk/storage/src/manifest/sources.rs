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
//!   several ends that cross one piece of hardware, which the host's hardware plugin names and
//!   its calibration measures (the chip-to-chip interconnect of a Grace, which both directions
//!   of both its GPUs' copies to and from host storage share);
//! - and an end that states its egress, ingress and duplex shares its duplex evenly between
//!   its directions while both run ([`Rates::phases`]): each runs at half the duplex (or its own
//!   rate, if less) until the shorter ends, and the longer then at its own rate. Measured on
//!   GB200, a GPU's directions ran at 823 GB/s alone and at 737-744 GB/s each while both ran,
//!   whatever bytes each carried, so no division of the duplex is the LP's to choose.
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
//! when `i/In + o/Eg ≥ 1` (0.9 + 0.89 on GB200): the time is then the larger of the two, so two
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
//! order one: bytes by the largest demand, time by the makespan of reading each demand whole
//! over its fastest link, which the optimum does not exceed.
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
        let unit = demands
            .iter()
            .map(|demand| demand.bytes)
            .fold(0.0_f64, f64::max);
        if time <= 0.0 || unit <= 0.0 {
            let none = demands
                .iter()
                .map(|demand| vec![0.0; demand.pairs.len()])
                .collect();
            return Ok((none, 0.0));
        }
        // A rate in bytes per second, as units of bytes per unit of time.
        let scaled = |rate: f64| rate * time / unit;

        let mut program = Program::new();
        let makespan = program.variable();
        let shares: Vec<Vec<usize>> = demands
            .iter()
            .map(|demand| demand.pairs.iter().map(|_| program.variable()).collect())
            .collect();
        // Each pair's columns, with the held bytes per byte of each over the pair's link.
        let mut on_pair: BTreeMap<&Pair, Vec<(usize, f64)>> = BTreeMap::new();
        for (demand, columns) in demands.iter().zip(&shares) {
            program.row(
                columns.iter().map(|&column| (column, 1.0)).collect(),
                Relation::Equal,
                demand.bytes / unit,
            );
            for ((pair, &column), &held) in demand.pairs.iter().zip(columns).zip(&demand.held) {
                on_pair.entry(pair).or_default().push((column, held));
            }
        }

        // Each resource: the shares crossing it, each at its bytes per byte (held bytes on a
        // link, bytes on an end or a pool), at most its rate times the makespan.
        let mut resources: Vec<(Vec<(usize, f64)>, f64)> = Vec::new();
        let mut leaving: BTreeMap<&LinkEnd, Vec<usize>> = BTreeMap::new();
        let mut entering: BTreeMap<&LinkEnd, Vec<usize>> = BTreeMap::new();
        let plain = |columns: Vec<usize>| columns.into_iter().map(|column| (column, 1.0)).collect();
        for (pair, columns) in &on_pair {
            resources.push((columns.clone(), self.link(pair)?));
            if pair.0 != pair.1 {
                let columns = columns.iter().map(|&(column, _)| column);
                leaving.entry(&pair.0).or_default().extend(columns.clone());
                entering.entry(&pair.1).or_default().extend(columns);
            }
        }
        for (links, rate) in &self.pools {
            let columns: Vec<usize> = links
                .iter()
                .filter_map(|pair| on_pair.get(pair))
                .flatten()
                .map(|&(column, _)| column)
                .collect();
            resources.push((plain(columns), *rate));
        }
        let ends: BTreeSet<&LinkEnd> = leaving.keys().chain(entering.keys()).copied().collect();
        for end in ends {
            let out = leaving.get(end).cloned().unwrap_or_default();
            let into = entering.get(end).cloned().unwrap_or_default();
            if let Some(&rate) = self.egress.get(end) {
                resources.push((plain(out.clone()), rate));
            }
            if let Some(&rate) = self.ingress.get(end) {
                resources.push((plain(into.clone()), rate));
            }
            if let Some(&rate) = self.duplex.get(end) {
                resources.push((plain(out.into_iter().chain(into).collect()), rate));
            }
        }
        // Each share's busy time: the time it occupies every resource it crosses.
        let mut busy: BTreeMap<usize, f64> = BTreeMap::new();
        // The phases of each end sending and receiving at once, in units of time per unit of
        // bytes: each column entering or leaving it at its coefficient.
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
                    // Seconds per byte, as units of time per unit of bytes.
                    let scaled_per_byte = per_byte * unit / time;
                    for &column in columns {
                        terms.push((column, scaled_per_byte));
                        *busy.entry(column).or_default() += scaled_per_byte;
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
            for &(column, per_byte) in &columns {
                *busy.entry(column).or_default() += per_byte / scaled(rate);
            }
            let mut terms = columns;
            terms.push((makespan, -scaled(rate)));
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
        let divided = shares
            .into_iter()
            .map(|columns| {
                columns
                    .into_iter()
                    .map(|column| values[column] * unit)
                    .collect()
            })
            .collect();
        // The makespan variable counts units of `time` seconds.
        Ok((divided, least * time))
    }
}
