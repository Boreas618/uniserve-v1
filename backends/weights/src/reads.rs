//! Positioned reads of a checkpoint's shards into host memory.
//!
//! A load copies each weight's bytes out of the shards: a tensor whole, the rows of a tensor a
//! rank holds a slice of, or a slice of each of hundreds of experts stacked into one weight.
//! Byte ranges are coalesced across small gaps (bounded by the filesystem's optimal I/O block
//! size) and split across host reader threads so storage bandwidth scales across local SSDs and
//! parallel cluster filesystems without filesystem- or model-specific constants.

use std::io;
use std::ops::Range;
use std::os::unix::fs::MetadataExt as _;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use service::ReadFile;

use crate::error::{Error, Result};

/// Fallback filesystem block size queried from `/` when a shard's metadata cannot be read.
fn root_blksize() -> u64 {
    static ROOT_BLKSIZE: OnceLock<u64> = OnceLock::new();
    *ROOT_BLKSIZE.get_or_init(|| {
        std::fs::metadata("/")
            .map(|meta| meta.blksize())
            .ok()
            .filter(|&size| size > 0)
            .unwrap_or(1)
    })
}

/// Process-wide bounded checkpoint I/O worker budget sized once to host CPU parallelism so
/// concurrent multi-rank weight loads share one global concurrency limit (preventing per-rank
/// thread multiplication) while keeping chunk planning aligned 1:1 with the actual worker count.
struct SharedIoBudget {
    capacity: usize,
    in_use: Mutex<usize>,
}

struct IoPermits {
    /// Total worker count granted to this gather (`>= 1`); `reserved` of those are held against
    /// `IO_BUDGET.in_use` (`workers - 1` helper threads when `workers > 1`, or `0` when running
    /// single-threaded on the caller).
    workers: usize,
    reserved: usize,
}

impl Drop for IoPermits {
    fn drop(&mut self) {
        if self.reserved == 0 {
            return;
        }
        let mut in_use = IO_BUDGET
            .in_use
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *in_use = in_use.saturating_sub(self.reserved);
    }
}

impl SharedIoBudget {
    fn new() -> Self {
        let capacity = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .max(1);
        Self {
            capacity,
            in_use: Mutex::new(0),
        }
    }

    /// Acquires a bounded worker count (`1..=service::fork_join_threads()`) from the process-wide
    /// host CPU budget without blocking, so concurrent multi-rank loads share one global thread
    /// ceiling and `even_share` matches `service::fork_join`'s actual worker count 1:1.
    fn acquire(&self) -> IoPermits {
        let max_per_gather = service::fork_join_threads().min(self.capacity).max(1);
        if max_per_gather <= 1 {
            return IoPermits {
                workers: 1,
                reserved: 0,
            };
        }
        let mut in_use = self
            .in_use
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let free = self.capacity.saturating_sub(1).saturating_sub(*in_use);
        let helpers = (max_per_gather - 1).min(free);
        *in_use += helpers;
        IoPermits {
            workers: 1 + helpers,
            reserved: helpers,
        }
    }
}

static IO_BUDGET: LazyLock<SharedIoBudget> = LazyLock::new(SharedIoBudget::new);

/// Read planning parameters derived directly from shard filesystem `st_blksize` and the exact
/// concurrency allocated for this gather from the process-wide I/O budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadPolicy {
    /// Maximum hole between two ranges of one shard read through rather than skipped.
    gap: u64,
    /// Target direct-read chunk size for splitting large contiguous tensors across readers.
    direct_chunk: u64,
    /// Maximum span of a hole-spanning read (which stages into a temporary host buffer).
    coalesced_span: u64,
    /// Exact worker count (calling thread + scoped helpers) executing this gather.
    readers: usize,
}

impl ReadPolicy {
    /// Derives a read policy from `shards`' filesystem `st_blksize`, the gather's `total_bytes`,
    /// and the exact `readers` budget granted to this gather.
    fn for_gather(shards: &[Shard<'_>], total_bytes: usize, readers: usize) -> Self {
        let blksize = shards
            .iter()
            .filter_map(|shard| std::fs::metadata(shard.path).ok())
            .map(|meta| meta.blksize())
            .filter(|&size| size > 0)
            .max()
            .unwrap_or_else(root_blksize);
        let readers = readers.max(1);
        let even_share = (total_bytes as u64).div_ceil(readers as u64);
        let direct_chunk = even_share.max(blksize);
        Self {
            gap: blksize,
            direct_chunk,
            coalesced_span: blksize,
            readers,
        }
    }
}

/// A shard a gather reads: the open file, and its path for the errors that name it.
pub(crate) struct Shard<'f> {
    pub(crate) file: &'f ReadFile,
    pub(crate) path: &'f Path,
}

/// One byte range a gather copies: `length` bytes at byte `offset` of shard `shard`, written at
/// byte `into` of the destination.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GatherSegment {
    pub(crate) shard: usize,
    pub(crate) offset: u64,
    pub(crate) length: usize,
    pub(crate) into: usize,
}

/// One positioned read: `length` bytes at `offset` of `shard`, which hold `pieces` (indices into
/// the gather's pieces). A read whose pieces leave no hole between them is read straight into
/// the destination.
struct Read {
    shard: usize,
    offset: u64,
    length: usize,
    pieces: Range<usize>,
    direct: bool,
}

/// Copies every piece of `pieces` from `shards` into `into`.
///
/// The pieces must lie in `into` in the order they are given, without overlapping; the bytes of
/// `into` no piece names are left as they are (the caller writes them, as an adapter's fused
/// values). Every read completes before this returns, whether or not one failed.
///
/// # Errors
///
/// The first read that fails, naming its shard; a shard shorter than a piece states is a shard
/// changed after it was opened.
pub(crate) fn read(shards: &[Shard<'_>], pieces: &[GatherSegment], into: &mut [u8]) -> Result<()> {
    let total_bytes: usize = pieces.iter().map(|piece| piece.length).sum();
    let permits = IO_BUDGET.acquire();
    let policy = ReadPolicy::for_gather(shards, total_bytes, permits.workers);
    let outcome = read_with_policy(shards, pieces, into, policy);
    drop(permits);
    outcome
}

fn read_with_policy(
    shards: &[Shard<'_>],
    pieces: &[GatherSegment],
    into: &mut [u8],
    policy: ReadPolicy,
) -> Result<()> {
    // Validate piece bounds, shard indices, and monotonic non-overlapping destinations before
    // planning or splitting `into`, so callers receive a structured error instead of a panic.
    let mut prev_end = 0_usize;
    for piece in pieces {
        if piece.shard >= shards.len() {
            return Err(Error::weight(
                "",
                format!(
                    "piece references shard {} out of {} open shards",
                    piece.shard,
                    shards.len()
                ),
            ));
        }
        let end = piece
            .into
            .checked_add(piece.length)
            .ok_or_else(|| Error::weight("", "piece destination offset overflows usize"))?;
        if piece.into < prev_end {
            return Err(Error::weight(
                "",
                format!(
                    "piece destination {} overlaps or precedes previous end {prev_end}",
                    piece.into
                ),
            ));
        }
        if end > into.len() {
            return Err(Error::weight(
                "",
                format!(
                    "piece destination {}..{end} exceeds destination buffer of {} bytes",
                    piece.into,
                    into.len()
                ),
            ));
        }
        prev_end = end;
    }

    let reads = plan(pieces, policy);

    // Each read's own part of the destination: the reads follow the pieces' order, so their
    // parts are consecutive and disjoint.
    let mut parts = Vec::with_capacity(reads.len());
    let mut rest = into;
    let mut consumed = 0;
    for read in &reads {
        let part = destination(read, pieces);
        let (from, to) = (part.start, part.end);
        if from < consumed || to < from || to - consumed > rest.len() {
            return Err(Error::weight(
                "",
                format!(
                    "planned read destination {from}..{to} is invalid after {consumed} consumed bytes"
                ),
            ));
        }

        let tail = std::mem::take(&mut rest);
        let (_, tail) = tail.split_at_mut(from - consumed);
        let (part, tail) = tail.split_at_mut(to - from);
        rest = tail;
        consumed = to;
        parts.push((read, part, from));
    }

    let readers = policy.readers.min(parts.len()).max(1);
    if readers <= 1 {
        return parts
            .into_iter()
            .try_for_each(|(read, part, at)| perform(shards, pieces, read, part, at));
    }

    // Readers pull planned reads from one queue through `service::fork_join` with `readers <=
    // service::fork_join_threads()` granted from the process-wide `IO_BUDGET`, so `even_share`
    // matches actual worker concurrency 1:1 and multi-rank loads share one host CPU budget.
    let queue = Mutex::new(parts.into_iter());
    let failed = AtomicBool::new(false);
    let first_error = Mutex::new(None);
    let slots = vec![(); readers];
    service::fork_join(&slots, |()| {
        while !failed.load(Ordering::Relaxed) {
            let next = queue.lock().map(|mut queue| queue.next()).ok().flatten();
            let Some((read, part, at)) = next else {
                break;
            };
            if let Err(error) = perform(shards, pieces, read, part, at) {
                failed.store(true, Ordering::Relaxed);
                if let Ok(mut slot) = first_error.lock() {
                    slot.get_or_insert(error);
                }
            }
        }
    });

    match first_error.into_inner() {
        Ok(Some(error)) => Err(error),
        Ok(None) => Ok(()),
        Err(_) => Err(Error::Unsupported(
            "a checkpoint reader panicked while it held the gather's error".to_owned(),
        )),
    }
}

/// Plans positioned reads under `policy`: coalesces consecutive pieces of one shard across holes
/// up to `policy.gap` within `policy.coalesced_span` (or `policy.direct_chunk` when contiguous),
/// and cuts oversized single pieces into `policy.direct_chunk`-byte reads.
fn plan(pieces: &[GatherSegment], policy: ReadPolicy) -> Vec<Read> {
    let direct_chunk = policy.direct_chunk.max(1);
    let coalesced_span = policy.coalesced_span.max(1);
    let mut reads = Vec::new();
    let mut at = 0;

    while at < pieces.len() {
        let first = pieces[at];

        // A piece larger than one direct chunk is split across readers in `direct_chunk` slices.
        if first.length as u64 > direct_chunk {
            let mut done = 0;
            while done < first.length {
                let length = (first.length - done).min(direct_chunk as usize);
                reads.push(Read {
                    shard: first.shard,
                    offset: first.offset + done as u64,
                    length,
                    pieces: at..at + 1,
                    direct: true,
                });
                done += length;
            }
            at += 1;
            continue;
        }

        // Coalesce subsequent pieces of the same shard whose gaps fit within `policy.gap` and
        // whose destination bytes are immediately adjacent.
        let mut end = first.offset + first.length as u64;
        let mut written = first.into + first.length;
        let mut direct = true;
        let mut next = at + 1;
        while let Some(piece) = pieces.get(next) {
            let next_direct = direct && piece.offset == end;
            let span_limit = if next_direct {
                direct_chunk
            } else {
                coalesced_span
            };
            let joins = piece.shard == first.shard
                && piece.offset >= end
                && piece.offset - end <= policy.gap
                && piece.into == written
                && piece.offset + piece.length as u64 - first.offset <= span_limit;
            if !joins {
                break;
            }

            direct = next_direct;
            end = piece.offset + piece.length as u64;
            written += piece.length;
            next += 1;
        }

        reads.push(Read {
            shard: first.shard,
            offset: first.offset,
            length: (end - first.offset) as usize,
            pieces: at..next,
            direct,
        });
        at = next;
    }
    reads
}

/// The bytes of the destination `read` writes: a read without holes lands where its first byte
/// goes and runs on for its length (a chunk of a long piece lands within that piece), and a read
/// across holes writes from its first piece's place to its last piece's end.
fn destination(read: &Read, pieces: &[GatherSegment]) -> Range<usize> {
    let first = pieces[read.pieces.start];
    let from = first.into + (read.offset - first.offset) as usize;

    if read.direct {
        from..from + read.length
    } else {
        let last = pieces[read.pieces.end - 1];
        from..last.into + last.length
    }
}

/// Performs `read` into `part`, the bytes of the destination from byte `at` that its pieces
/// cover.
fn perform(
    shards: &[Shard<'_>],
    pieces: &[GatherSegment],
    read: &Read,
    part: &mut [u8],
    at: usize,
) -> Result<()> {
    let shard = &shards[read.shard];
    let failed = |source: io::Error| match source.kind() {
        io::ErrorKind::UnexpectedEof => Error::Checkpoint {
            path: shard.path.to_path_buf(),
            problem: format!(
                "ends before byte {}, which its header states: the shard changed after it was \
                 opened",
                read.offset + read.length as u64
            ),
        },
        _ => Error::Io {
            path: shard.path.to_path_buf(),
            source,
        },
    };

    if read.direct {
        // The pieces lie back to back in the shard as in the destination, or this is one chunk
        // of a long piece: the read lands where the bytes go, which is the whole of `part`.
        return shard.file.read_exact_at(part, read.offset).map_err(failed);
    }

    // The read covers holes: it lands in a buffer of its own, and each piece is copied out.
    let mut covered = vec![0_u8; read.length];
    shard
        .file
        .read_exact_at(&mut covered, read.offset)
        .map_err(failed)?;
    for piece in &pieces[read.pieces.clone()] {
        let from = (piece.offset - read.offset) as usize;
        let to = piece.into - at;
        part[to..to + piece.length].copy_from_slice(&covered[from..from + piece.length]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::Write as _;

    /// A shard of `bytes` bytes whose byte `i` is `i % 251`, so every range reads distinctly.
    fn shard(bytes: usize) -> (tempfile::NamedTempFile, Vec<u8>) {
        let content = (0..bytes).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&content).unwrap();
        (file, content)
    }

    /// The pieces `ranges` of shard 0, concatenated in order.
    fn pieces(ranges: &[Range<usize>]) -> Vec<GatherSegment> {
        let mut into = 0;
        ranges
            .iter()
            .map(|range| {
                let piece = GatherSegment {
                    shard: 0,
                    offset: range.start as u64,
                    length: range.len(),
                    into,
                };
                into += range.len();
                piece
            })
            .collect()
    }

    /// Reads `ranges` of a shard of `bytes` bytes and compares them with the shard's bytes.
    fn reads_as_the_file_holds(bytes: usize, ranges: &[Range<usize>], policy: Option<ReadPolicy>) {
        let (file, content) = shard(bytes);
        let opened = ReadFile::open(file.path()).unwrap();
        let shards = [Shard {
            file: &opened,
            path: file.path(),
        }];

        let pieces = pieces(ranges);
        let total = ranges.iter().map(ExactSizeIterator::len).sum();
        let mut into = vec![0_u8; total];
        match policy {
            Some(policy) => read_with_policy(&shards, &pieces, &mut into, policy).unwrap(),
            None => read(&shards, &pieces, &mut into).unwrap(),
        }

        let expected = ranges
            .iter()
            .flat_map(|range| content[range.clone()].iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(into, expected);
    }

    #[test]
    fn a_whole_range_longer_than_a_chunk_reads_as_the_file_holds_it() {
        let policy = ReadPolicy {
            gap: 4096,
            direct_chunk: 16_384,
            coalesced_span: 65_536,
            readers: 4,
        };
        let bytes = 3 * policy.direct_chunk as usize + 1_234;
        reads_as_the_file_holds(bytes, std::slice::from_ref(&(7..bytes - 3)), Some(policy));
    }

    #[test]
    fn a_column_slice_of_every_row_reads_as_the_file_holds_it() {
        // 3000 rows of 1152 bytes, the third quarter of each: holes far below the gap.
        let (rows, width) = (3000, 1152);
        let ranges = (0..rows)
            .map(|row| row * width + 576..row * width + 864)
            .collect::<Vec<_>>();
        reads_as_the_file_holds(rows * width, &ranges, None);
    }

    #[test]
    fn ranges_apart_by_more_than_the_gap_and_out_of_order_read_as_the_file_holds_them() {
        let policy = ReadPolicy {
            gap: 4096,
            direct_chunk: 65_536,
            coalesced_span: 65_536,
            readers: 2,
        };
        let gap = policy.gap as usize;
        let bytes = 6 * gap;
        let ranges = [
            4 * gap..4 * gap + 100,
            10..20,
            gap * 3..gap * 3 + 1,
            0..bytes,
        ];
        reads_as_the_file_holds(bytes, &ranges, Some(policy));
    }

    #[test]
    fn a_shard_shorter_than_its_pieces_is_refused_by_name() {
        let (file, _) = shard(1000);
        let opened = ReadFile::open(file.path()).unwrap();
        let shards = [Shard {
            file: &opened,
            path: file.path(),
        }];

        let pieces = pieces(std::slice::from_ref(&(900..1100)));
        let mut into = vec![0_u8; 200];
        let error = read(&shards, &pieces, &mut into).unwrap_err().to_string();
        assert!(error.contains("ends before byte 1100"), "{error}");
    }

    #[test]
    fn out_of_order_or_overlapping_pieces_return_error_instead_of_panicking() {
        let (file, _) = shard(64);
        let opened = ReadFile::open(file.path()).unwrap();
        let shards = [Shard {
            file: &opened,
            path: file.path(),
        }];
        let mut into = vec![0_u8; 32];

        // Overlapping destination ranges.
        let overlapping = [
            GatherSegment {
                shard: 0,
                offset: 0,
                length: 16,
                into: 0,
            },
            GatherSegment {
                shard: 0,
                offset: 16,
                length: 16,
                into: 8,
            },
        ];
        assert!(read(&shards, &overlapping, &mut into).is_err());

        // Out-of-bounds destination.
        let oob = [GatherSegment {
            shard: 0,
            offset: 0,
            length: 40,
            into: 0,
        }];
        assert!(read(&shards, &oob, &mut into).is_err());
    }
}
