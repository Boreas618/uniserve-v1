//! The rounds a manifest's copies run in: a decomposition of the copies between GPUs into
//! permutations, so that in each round every GPU sends to one GPU and receives from one.
//!
//! Copies that run free contend at the ends: two sources copying into one GPU share its
//! ingress while a third GPU idles, and the slowest end finishes far past the bound every end's
//! bytes over its rate states (on GB200, measured 1.44-1.74 times the bound for an all-to-all,
//! against 1.04 times with the copies in permutation rounds separated by a barrier).
//!
//! The time each pair of GPUs needs (`t[s][d]`, its bytes over the pair's rate: the least of its
//! link's bandwidth, the source's egress and the destination's ingress, since in a round the
//! pair has both ends to itself) forms a matrix whose largest row or column sum `L` bounds every
//! schedule. Idle time is added to cells until every row and column sums to `L`; such a matrix is
//! a sum of permutation matrices, each weighted by a duration (Birkhoff-von Neumann). Each round
//! takes a perfect matching of the cells left, the one whose least cell is largest (so rounds
//! are few), for that least cell's time; the rounds' durations sum to `L`. A pair's bytes go to
//! its rounds in order, its real time before its idle time, cut at whole rows.
//!
//! Copies that do not cross between two GPUs (host storage, a GPU's own storage) use other
//! hardware, and are cut across the rounds in proportion to the rounds' durations, so that they
//! run beside the GPU copies of every round instead of lengthening one.

use std::collections::BTreeMap;

use super::Copy;
use crate::protocol::{EndBandwidth, LinkBandwidth, LinkEnd, Region, Rounds, Span as TransferSpan};
use crate::records::Location;

/// Cells below this share of the bound are rounding, not time.
const EPSILON: f64 = 1e-9;

/// The copies in round order and the rounds' starts ([`crate::transfer::Rounds`]): the index of
/// the first copy of each round after the first; and the seconds the rounds take in sum, each
/// round as long as its slowest pair of GPUs (the bound of the copies between GPUs, `L`).
pub(super) struct Schedule {
    pub(super) copies: Vec<Copy>,
    pub(super) starts: Vec<u32>,
    pub(super) seconds: f64,
}

/// The rounds of `copies`, each with the source and destination GPU (indices below `gpus`) of
/// a copy between two GPUs, and `None` for any other copy; `rate` is the bytes per second of the
/// pair `(source, destination)` in a round of its own.
pub(super) fn schedule(
    copies: Vec<(Copy, Option<(usize, usize)>)>,
    gpus: usize,
    rate: impl Fn(usize, usize) -> f64,
) -> Schedule {
    // Each pair's copies, in order, and the time they take.
    let mut pairs: BTreeMap<(usize, usize), Vec<Copy>> = BTreeMap::new();
    let mut others = Vec::new();
    for (copy, pair) in copies {
        match pair.filter(|(source, destination)| source != destination) {
            Some(between) if rate(between.0, between.1) > 0.0 => {
                pairs.entry(between).or_default().push(copy);
            }
            _ => others.push(copy),
        }
    }
    let mut time = vec![vec![0.0; gpus]; gpus];
    for (&(source, destination), held) in &pairs {
        let bytes: u64 = held.iter().map(Copy::bytes).sum();
        time[source][destination] = bytes as f64 / rate(source, destination);
    }

    let rounds = decompose(&time);
    let seconds = rounds.iter().map(|(_, duration)| duration).sum();
    if rounds.len() < 2 {
        let mut copies: Vec<Copy> = pairs.into_values().flatten().collect();
        copies.extend(others);
        return Schedule {
            copies,
            starts: Vec::new(),
            seconds,
        };
    }

    // Each pair's real time in each round: its time is spent before the idle time added to its
    // cell, in the rounds' order.
    let mut by_round: Vec<Vec<Copy>> = vec![Vec::new(); rounds.len()];
    for (&(source, destination), held) in &pairs {
        let mut left = time[source][destination];
        let shares: Vec<f64> = rounds
            .iter()
            .map(|(matching, duration)| {
                if matching[source] != destination {
                    return 0.0;
                }
                let real = duration.min(left);
                left -= real;
                real
            })
            .collect();
        for (round, part) in cut(held, &shares).into_iter().enumerate() {
            by_round[round].extend(part);
        }
    }
    let durations: Vec<f64> = rounds.iter().map(|(_, duration)| *duration).collect();
    for (round, part) in cut(&others, &durations).into_iter().enumerate() {
        by_round[round].extend(part);
    }

    let mut copies = Vec::new();
    let mut starts = Vec::new();
    for part in by_round.into_iter().filter(|part| !part.is_empty()) {
        if !copies.is_empty() {
            starts.push(copies.len() as u32);
        }
        copies.extend(part);
    }
    Schedule {
        copies,
        starts,
        seconds,
    }
}

/// The permutation rounds of the square time matrix `time`, each the destination of every
/// source and its duration in seconds; none when nothing takes time.
fn decompose(time: &[Vec<f64>]) -> Vec<(Vec<usize>, f64)> {
    let n = time.len();
    let rows: Vec<f64> = time.iter().map(|row| row.iter().sum()).collect();
    let columns: Vec<f64> = (0..n)
        .map(|column| time.iter().map(|row| row[column]).sum())
        .collect();
    let bound = rows.iter().chain(&columns).copied().fold(0.0, f64::max);
    if bound <= 0.0 {
        return Vec::new();
    }

    // Idle time fills every row and column to the bound: each cell takes the least of what its
    // row and its column lack, which fills them all, since every row and every column lack the
    // same total.
    let mut cells = time.to_vec();
    let mut row_lack: Vec<f64> = rows.iter().map(|sum| bound - sum).collect();
    let mut column_lack: Vec<f64> = columns.iter().map(|sum| bound - sum).collect();
    for (row, cells) in cells.iter_mut().enumerate() {
        for (column, cell) in cells.iter_mut().enumerate() {
            let idle = row_lack[row].min(column_lack[column]).max(0.0);
            *cell += idle;
            row_lack[row] -= idle;
            column_lack[column] -= idle;
        }
    }

    let floor = bound * EPSILON;
    let mut rounds = Vec::new();
    // A decomposition of an n by n matrix takes at most (n - 1)^2 + 1 permutations.
    for _ in 0..(n - 1) * (n - 1) + 1 {
        let Some(matching) = widest_matching(&cells, floor) else {
            break;
        };
        let duration = (0..n)
            .map(|row| cells[row][matching[row]])
            .fold(f64::INFINITY, f64::min);
        for (row, cells) in cells.iter_mut().enumerate() {
            cells[matching[row]] -= duration;
        }
        rounds.push((matching, duration));
    }
    rounds
}

/// The perfect matching of rows to columns over cells above `floor` whose least cell is
/// largest; `None` when no perfect matching is left.
fn widest_matching(cells: &[Vec<f64>], floor: f64) -> Option<Vec<usize>> {
    let mut thresholds: Vec<f64> = cells
        .iter()
        .flatten()
        .copied()
        .filter(|cell| *cell > floor)
        .collect();
    thresholds.sort_by(f64::total_cmp);
    thresholds.dedup();
    // The largest threshold with a perfect matching over the cells at or above it.
    let (mut low, mut high) = (0, thresholds.len());
    let mut best = None;
    while low < high {
        let middle = (low + high) / 2;
        match perfect(cells, thresholds[middle]) {
            Some(matching) => {
                best = Some(matching);
                low = middle + 1;
            }
            None => high = middle,
        }
    }
    best
}

/// A perfect matching of rows to columns over the cells at or above `threshold`, by augmenting
/// paths; `None` when there is none.
fn perfect(cells: &[Vec<f64>], threshold: f64) -> Option<Vec<usize>> {
    let n = cells.len();
    let mut owner: Vec<Option<usize>> = vec![None; n];
    fn augment(
        row: usize,
        cells: &[Vec<f64>],
        threshold: f64,
        seen: &mut [bool],
        owner: &mut [Option<usize>],
    ) -> bool {
        for column in 0..cells.len() {
            if cells[row][column] >= threshold && !seen[column] {
                seen[column] = true;
                let free = match owner[column] {
                    None => true,
                    Some(other) => augment(other, cells, threshold, seen, owner),
                };
                if free {
                    owner[column] = Some(row);
                    return true;
                }
            }
        }
        false
    }
    for row in 0..n {
        let mut seen = vec![false; n];
        if !augment(row, cells, threshold, &mut seen, &mut owner) {
            return None;
        }
    }
    let mut matching = vec![0; n];
    for (column, row) in owner.into_iter().enumerate() {
        matching[row?] = column;
    }
    Some(matching)
}

/// `copies`, in order, cut into one part per share of `shares`, each part holding the share's
/// fraction of the copies' bytes, cut at whole rows (a copy of one row at whole bytes); the last
/// non-empty share takes what the rounding leaves.
fn cut(copies: &[Copy], shares: &[f64]) -> Vec<Vec<Copy>> {
    let mut parts = vec![Vec::new(); shares.len()];
    let total_share: f64 = shares.iter().sum();
    let total: u64 = copies.iter().map(Copy::bytes).sum();
    if total == 0 || total_share <= 0.0 {
        if let Some(first) = parts.first_mut() {
            first.extend_from_slice(copies);
        }
        return parts;
    }
    let last = shares.iter().rposition(|share| *share > 0.0).unwrap_or(0);

    let mut pending: std::collections::VecDeque<Copy> = copies.iter().copied().collect();
    let mut taken = 0.0;
    for (index, share) in shares.iter().enumerate() {
        taken += share;
        // The bytes this part may hold: up to its cumulative share of the total.
        let mut room = if index == last {
            u64::MAX
        } else {
            let through = (total as f64 * taken / total_share).round() as u64;
            let placed: u64 = parts.iter().flatten().map(Copy::bytes).sum();
            through.saturating_sub(placed)
        };
        while room > 0 {
            let Some(copy) = pending.pop_front() else {
                break;
            };
            if copy.bytes() <= room {
                room -= copy.bytes();
                parts[index].push(copy);
                continue;
            }
            let (head, tail) = split(copy, room);
            if let Some(head) = head {
                room -= head.bytes();
                parts[index].push(head);
            }
            pending.push_front(tail);
            break;
        }
    }
    parts
}

/// `copy` cut into a head of at most `bytes` and the tail after it: whole rows of a copy of
/// several rows, whole bytes of a copy of one row; no head when not one row (or byte) fits.
fn split(copy: Copy, bytes: u64) -> (Option<Copy>, Copy) {
    if copy.rows > 1 {
        let rows = bytes / copy.length;
        if rows == 0 {
            return (None, copy);
        }
        let head = Copy { rows, ..copy };
        let mut tail = Copy {
            rows: copy.rows - rows,
            ..copy
        };
        tail.source.offset += rows * copy.source_pitch;
        tail.target.offset += rows * copy.target_pitch;
        return (Some(head), tail);
    }
    if bytes == 0 {
        return (None, copy);
    }
    let head = Copy {
        length: bytes,
        ..copy
    };
    let mut tail = Copy {
        length: copy.length - bytes,
        ..copy
    };
    tail.source.offset += bytes;
    tail.target.offset += bytes;
    (Some(head), tail)
}

/// Schedules contiguous transfer [`TransferSpan`]s across local GPUs into permutation [`Rounds`]
/// using the same Birkhoff-von Neumann decomposition as [`schedule`], so multi-GPU conversion
/// waves do not contend at shared NVLink ingress/egress ports.
pub fn schedule_spans(
    spans: Vec<TransferSpan>,
    links: &[LinkBandwidth],
    ends: &[EndBandwidth],
) -> (Vec<TransferSpan>, Rounds) {
    let gpu_of = |region: &Region| match region {
        Region::Tensor {
            at: Some(Location::Device { gpu }),
            ..
        } => Some(*gpu),
        _ => None,
    };
    let mut gpus: Vec<[u8; 16]> = Vec::new();
    let mut index_of = |gpu: [u8; 16]| match gpus.iter().position(|known| *known == gpu) {
        Some(pos) => pos,
        None => {
            gpus.push(gpu);
            gpus.len() - 1
        }
    };

    let mut pairs: BTreeMap<(usize, usize), Vec<TransferSpan>> = BTreeMap::new();
    let mut others: Vec<TransferSpan> = Vec::new();
    for span in spans {
        match (gpu_of(&span.source), gpu_of(&span.destination)) {
            (Some(src), Some(dst)) if src != dst => {
                let pair = (index_of(src), index_of(dst));
                pairs.entry(pair).or_default().push(span);
            }
            _ => others.push(span),
        }
    }
    if pairs.len() < 2 {
        let mut all: Vec<TransferSpan> = pairs.into_values().flatten().collect();
        all.extend(others);
        return (all, Rounds::default());
    }

    let rate = |source: usize, destination: usize| -> f64 {
        let from = LinkEnd::Device { gpu: gpus[source] };
        let into = LinkEnd::Device {
            gpu: gpus[destination],
        };
        let link = links
            .iter()
            .filter(|measured| {
                let src_match = match &measured.link.source {
                    LinkEnd::Remote { gpu: Some(gpu), .. } => *gpu == gpus[source],
                    end => *end == from,
                };
                src_match && measured.link.destination == into
            })
            .map(|measured| measured.bytes_per_second as f64)
            .fold(0.0_f64, f64::max);
        let egress = ends
            .iter()
            .find(|e| e.end == from && e.egress > 0)
            .map_or(f64::INFINITY, |e| e.egress as f64);
        let ingress = ends
            .iter()
            .find(|e| e.end == into && e.ingress > 0)
            .map_or(f64::INFINITY, |e| e.ingress as f64);
        let effective = link.min(egress).min(ingress);
        if effective > 0.0 { effective } else { 1.0 }
    };

    let n = gpus.len();
    let mut time = vec![vec![0.0; n]; n];
    for (&(source, destination), held) in &pairs {
        let bytes: u64 = held.iter().map(|span| span.bytes * span.rows).sum();
        time[source][destination] = bytes as f64 / rate(source, destination);
    }

    let rounds = decompose(&time);
    if rounds.len() < 2 {
        let mut all: Vec<TransferSpan> = pairs.into_values().flatten().collect();
        all.extend(others);
        return (all, Rounds::default());
    }

    let mut by_round: Vec<Vec<TransferSpan>> = vec![Vec::new(); rounds.len()];
    for (&(source, destination), held) in &pairs {
        let mut left = time[source][destination];
        let shares: Vec<f64> = rounds
            .iter()
            .map(|(matching, duration)| {
                if matching[source] != destination {
                    return 0.0;
                }
                let real = duration.min(left);
                left -= real;
                real
            })
            .collect();
        for (round, part) in cut_spans(held, &shares).into_iter().enumerate() {
            by_round[round].extend(part);
        }
    }
    let durations: Vec<f64> = rounds.iter().map(|(_, duration)| *duration).collect();
    for (round, part) in cut_spans(&others, &durations).into_iter().enumerate() {
        by_round[round].extend(part);
    }

    let mut ordered = Vec::new();
    let mut starts = Vec::new();
    for part in by_round.into_iter().filter(|part| !part.is_empty()) {
        if !ordered.is_empty() {
            starts.push(ordered.len() as u32);
        }
        ordered.extend(part);
    }
    (ordered, Rounds(starts))
}

fn cut_spans(spans: &[TransferSpan], shares: &[f64]) -> Vec<Vec<TransferSpan>> {
    let mut parts: Vec<Vec<TransferSpan>> = vec![Vec::new(); shares.len()];
    let total_share: f64 = shares.iter().sum();
    let total: u64 = spans.iter().map(|s| s.bytes * s.rows).sum();
    if total == 0 || total_share <= 0.0 {
        return parts;
    }
    let last = shares.iter().rposition(|share| *share > 0.0).unwrap_or(0);
    let mut pending: std::collections::VecDeque<TransferSpan> = spans.iter().cloned().collect();
    let mut taken = 0.0;
    for (index, &share) in shares.iter().enumerate() {
        if share <= 0.0 {
            continue;
        }
        taken += share;
        let mut room = if index == last {
            u64::MAX
        } else {
            let through = (total as f64 * taken / total_share).round() as u64;
            let placed: u64 = parts.iter().flatten().map(|s| s.bytes * s.rows).sum();
            through.saturating_sub(placed)
        };
        while room > 0 {
            let Some(span) = pending.pop_front() else {
                break;
            };
            let span_bytes = span.bytes * span.rows;
            if span_bytes <= room {
                room -= span_bytes;
                parts[index].push(span);
                continue;
            }
            let (head, tail) = split_span(span, room);
            if let Some(head) = head {
                room -= head.bytes * head.rows;
                parts[index].push(head);
            }
            pending.push_front(tail);
            break;
        }
    }
    parts
}

fn split_span(span: TransferSpan, bytes: u64) -> (Option<TransferSpan>, TransferSpan) {
    if span.rows > 1 {
        let rows = bytes / span.bytes;
        if rows == 0 {
            return (None, span);
        }
        let head = TransferSpan {
            rows,
            ..span.clone()
        };
        let tail = TransferSpan {
            source_offset: span.source_offset + rows * span.source_pitch,
            destination_offset: span.destination_offset + rows * span.destination_pitch,
            rows: span.rows - rows,
            ..span
        };
        return (Some(head), tail);
    }
    if bytes == 0 {
        return (None, span);
    }
    let head = TransferSpan {
        bytes,
        source_pitch: bytes,
        destination_pitch: bytes,
        ..span.clone()
    };
    let tail_bytes = span.bytes - bytes;
    let tail = TransferSpan {
        source_offset: span.source_offset + bytes,
        destination_offset: span.destination_offset + bytes,
        bytes: tail_bytes,
        source_pitch: tail_bytes,
        destination_pitch: tail_bytes,
        ..span
    };
    (Some(head), tail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{Endpoint, Space};

    /// A copy of `rows` rows of 16 bytes from source rank `source` into target rank `target`.
    fn copy(source: u32, target: u32, rows: u64) -> Copy {
        let endpoint = |rank| Endpoint {
            rank,
            space: Space::Storage { storage: 0 },
            offset: 0,
        };
        Copy {
            source: endpoint(source),
            target: endpoint(target),
            length: 16,
            rows,
            source_pitch: 16,
            target_pitch: 16,
        }
    }

    #[test]
    fn schedule_spans_preserves_full_coverage_across_permutation_rounds() {
        use crate::Key;
        use crate::protocol::{Link, LinkBandwidth};

        let gpu = |i: u8| [i + 1; 16];
        let mut links = Vec::new();
        for s in 0..4u8 {
            for d in 0..4u8 {
                links.push(LinkBandwidth {
                    link: Link {
                        source: LinkEnd::Device { gpu: gpu(s) },
                        destination: LinkEnd::Device { gpu: gpu(d) },
                    },
                    bytes_per_second: 100_000_000_000,
                });
            }
        }
        // TP4 -> TP2 wave: GPU 0 receives from GPU 0 + GPU 1; GPU 1 receives from GPU 2 + GPU 3.
        let dst0 = Key([0x10; 32]);
        let dst1 = Key([0x11; 32]);
        let span =
            |src_gpu: u8, dst_gpu: u8, dst_key: Key, dst_off: u64, bytes: u64| TransferSpan {
                source: Region::Tensor {
                    key: Key([src_gpu; 32]),
                    at: Some(Location::Device { gpu: gpu(src_gpu) }),
                },
                source_offset: 0,
                destination: Region::Tensor {
                    key: dst_key,
                    at: Some(Location::Device { gpu: gpu(dst_gpu) }),
                },
                destination_offset: dst_off,
                bytes,
                rows: 1,
                source_pitch: bytes,
                destination_pitch: bytes,
            };
        let input = vec![
            span(0, 0, dst0, 0, 1024),
            span(1, 0, dst0, 1024, 1024),
            span(2, 1, dst1, 0, 1024),
            span(3, 1, dst1, 1024, 1024),
        ];
        let (ordered, rounds) = schedule_spans(input, &links, &[]);
        // GPU 1 has two inter-GPU senders (GPU 2 and GPU 3) -> 2 permutation rounds.
        assert_eq!(rounds.0.len(), 1, "expected 2 rounds, got {:?}", rounds.0);
        let total_dst0: u64 = ordered
            .iter()
            .filter(|s| matches!(s.destination, Region::Tensor { key, .. } if key == dst0))
            .map(|s| s.bytes)
            .sum();
        let total_dst1: u64 = ordered
            .iter()
            .filter(|s| matches!(s.destination, Region::Tensor { key, .. } if key == dst1))
            .map(|s| s.bytes)
            .sum();
        assert_eq!(total_dst0, 2048);
        assert_eq!(total_dst1, 2048);
    }

    /// The bytes each round moves between each pair, by round.
    fn moved(
        schedule: &Schedule,
        pairs: &[Option<(usize, usize)>],
    ) -> Vec<BTreeMap<(usize, usize), u64>> {
        let mut bounds = vec![0];
        bounds.extend(schedule.starts.iter().map(|&start| start as usize));
        bounds.push(schedule.copies.len());
        bounds
            .windows(2)
            .map(|range| {
                let mut round = BTreeMap::new();
                for copy in &schedule.copies[range[0]..range[1]] {
                    let pair = pairs[copy.source.rank as usize * 4 + copy.target.rank as usize];
                    if let Some(pair) = pair {
                        *round.entry(pair).or_insert(0) += copy.bytes();
                    }
                }
                round
            })
            .collect()
    }

    /// An all-to-all of four GPUs, 1 600 bytes between each pair at 100 B/s, runs in three
    /// rounds of 16 s, each a permutation: every GPU sends to one GPU and receives from one, and
    /// every pair moves all of its bytes.
    #[test]
    fn an_all_to_all_runs_in_permutation_rounds_at_its_bound() {
        let mut copies = Vec::new();
        let mut pairs = vec![None; 16];
        for source in 0..4 {
            for target in 0..4 {
                if source != target {
                    pairs[source * 4 + target] = Some((source, target));
                    copies.push((
                        copy(source as u32, target as u32, 100),
                        Some((source, target)),
                    ));
                }
            }
        }
        let schedule = schedule(copies, 4, |_, _| 100.0);
        let rounds = moved(&schedule, &pairs);
        assert_eq!(rounds.len(), 3, "{rounds:?}");
        let mut total: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        for round in &rounds {
            let sources: Vec<usize> = round.keys().map(|pair| pair.0).collect();
            let mut targets: Vec<usize> = round.keys().map(|pair| pair.1).collect();
            targets.sort_unstable();
            assert_eq!(sources, vec![0, 1, 2, 3], "{round:?}");
            assert_eq!(targets, vec![0, 1, 2, 3], "{round:?}");
            for (pair, bytes) in round {
                *total.entry(*pair).or_insert(0) += bytes;
            }
        }
        assert!(total.values().all(|bytes| *bytes == 1_600), "{total:?}");
    }

    /// Copies of uneven pairs are cut at whole rows across the rounds their pair takes part in,
    /// and copies that cross no pair of GPUs are cut across every round: no byte is lost or
    /// copied twice, and a single pair keeps one round.
    #[test]
    fn copies_are_cut_at_whole_rows_and_keep_every_byte() {
        let mut copies = vec![
            (copy(0, 1, 300), Some((0, 1))),
            (copy(1, 2, 70), Some((1, 2))),
            (copy(2, 0, 130), Some((2, 0))),
            (copy(0, 2, 50), Some((0, 2))),
            (copy(3, 3, 90), None),
        ];
        copies.push((copy(1, 0, 10), Some((1, 0))));
        let before: u64 = copies.iter().map(|(copy, _)| copy.bytes()).sum();
        let schedule = schedule(copies, 3, |_, _| 100.0);
        let after: u64 = schedule.copies.iter().map(Copy::bytes).sum();
        assert_eq!(after, before);
        assert!(!schedule.starts.is_empty());
        for copy in &schedule.copies {
            assert_eq!(copy.length, 16, "{copy:?}");
            assert!(copy.rows > 0, "{copy:?}");
        }

        let single = schedule_of_one();
        assert!(single.starts.is_empty());
        assert_eq!(single.copies.len(), 2);
    }

    fn schedule_of_one() -> Schedule {
        schedule(
            vec![(copy(0, 1, 10), Some((0, 1))), (copy(3, 3, 5), None)],
            2,
            |_, _| 100.0,
        )
    }
}
