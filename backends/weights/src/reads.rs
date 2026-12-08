//! Positioned reads of a checkpoint's shards into host memory.
//!
//! A load copies each weight's bytes out of the shards: a tensor whole, the rows of a tensor a
//! rank holds a slice of, or a slice of each of hundreds of experts stacked into one weight. The
//! copy costs what the storage costs, so a weight's byte ranges are read the way a parallel
//! filesystem delivers its bandwidth: as few large positioned reads (`pread(2)`) as the ranges
//! allow, several in flight at once.
//!
//! - **Coalesced.** Consecutive ranges of one shard whose gap is at most [`GAP`] bytes are read
//!   as one range, the gap included, and their bytes are then copied out of it: a column slice of
//!   every row of a matrix is one read of the matrix rather than a read per row. A read of the
//!   gap costs less than the fixed cost of another request when the gap is at most what the
//!   storage transfers in that fixed cost (about 1 MiB at the 6 GB/s a single stream of the
//!   deployment's Lustre delivers).
//! - **Chunked.** A read longer than [`CHUNK`] bytes is cut into reads of [`CHUNK`] bytes, so a
//!   large tensor is read by every reader at once.
//! - **Parallel.** The reads of one gather run on up to [`READERS`] threads, each writing the
//!   bytes it read into its own part of the destination. One stream of the deployment's Lustre
//!   reads a cold shard at about 6 GB/s, four at about 9 GB/s, and the host reads about 14 GB/s
//!   over several shards at once: a rank's load keeps several reads in flight, and the ranks of a
//!   process load at once.
//!
//! A shard is read through the page cache like any file read, so the ranks of one host that read
//! the same bytes (each its slice of one matrix) share the storage's transfer. Reading, rather
//! than faulting the pages of a mapping in, is what keeps the requests large: a fault reads the
//! window the filesystem's read-ahead allows around one page, and the ranks' interleaved slices
//! of the same shards defeat the read-ahead's detection of a stream, so a load through a mapping
//! read DeepSeek-V4.1 at a twentieth of what the storage delivers.

use std::fs::File;
use std::io;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{Error, Result};

/// The longest hole between two ranges of one shard that is read through rather than skipped.
const GAP: u64 = 1 << 20;

/// The longest single read: a longer range, or a coalesced run of ranges, is cut into reads of
/// this length, the unit the readers share a gather's work in. At 6 GB/s a stream transfers it in
/// under 3 ms, against a request's fixed cost of a fraction of a millisecond.
const CHUNK: u64 = 16 << 20;

/// The threads one gather reads with at most.
const READERS: usize = 8;

/// A shard a gather reads: the open file, and its path for the errors that name it.
pub(crate) struct Shard<'f> {
    pub(crate) file: &'f File,
    pub(crate) path: &'f Path,
}

/// One byte range a gather copies: `length` bytes at byte `offset` of shard `shard`, written at
/// byte `into` of the destination.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Piece {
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
pub(crate) fn read(shards: &[Shard<'_>], pieces: &[Piece], into: &mut [u8]) -> Result<()> {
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

    let reads = plan(pieces);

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

    let readers = READERS.min(parts.len());
    if readers <= 1 {
        return parts
            .into_iter()
            .try_for_each(|(read, part, at)| perform(shards, pieces, read, part, at));
    }

    // The readers take the reads in order from one queue: a gather's reads are of similar
    // lengths, so taking the next free one keeps every reader busy without a schedule.
    let queue = Mutex::new(parts.into_iter());
    let failed = AtomicBool::new(false);
    let first_error = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..readers {
            scope.spawn(|| {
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

/// The reads that copy `pieces`: consecutive pieces of one shard coalesced across holes of at
/// most [`GAP`] bytes into reads of at most [`CHUNK`] bytes, and a longer piece cut into reads of
/// [`CHUNK`] bytes.
fn plan(pieces: &[Piece]) -> Vec<Read> {
    let mut reads = Vec::new();
    let mut at = 0;

    while at < pieces.len() {
        let first = pieces[at];

        // A piece of more than a chunk is read alone, in chunks.
        if first.length as u64 > CHUNK {
            let mut done = 0;
            while done < first.length {
                let length = (first.length - done).min(CHUNK as usize);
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

        // The run of pieces one read covers: of the same shard, each after the last within a
        // hole of `GAP`, written right after the last in the destination, and the whole within a
        // chunk.
        let mut end = first.offset + first.length as u64;
        let mut written = first.into + first.length;
        let mut direct = true;
        let mut next = at + 1;
        while let Some(piece) = pieces.get(next) {
            let joins = piece.shard == first.shard
                && piece.offset >= end
                && piece.offset - end <= GAP
                && piece.into == written
                && piece.offset + piece.length as u64 - first.offset <= CHUNK;
            if !joins {
                break;
            }

            direct &= piece.offset == end;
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
fn destination(read: &Read, pieces: &[Piece]) -> Range<usize> {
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
    pieces: &[Piece],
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
    fn pieces(ranges: &[Range<usize>]) -> Vec<Piece> {
        let mut into = 0;
        ranges
            .iter()
            .map(|range| {
                let piece = Piece {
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
    fn reads_as_the_file_holds(bytes: usize, ranges: &[Range<usize>]) {
        let (file, content) = shard(bytes);
        let opened = File::open(file.path()).unwrap();
        let shards = [Shard {
            file: &opened,
            path: file.path(),
        }];

        let pieces = pieces(ranges);
        let total = ranges.iter().map(ExactSizeIterator::len).sum();
        let mut into = vec![0_u8; total];
        read(&shards, &pieces, &mut into).unwrap();

        let expected = ranges
            .iter()
            .flat_map(|range| content[range.clone()].iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(into, expected);
    }

    #[test]
    fn a_whole_range_longer_than_a_chunk_reads_as_the_file_holds_it() {
        let bytes = 2 * CHUNK as usize + 12_345;
        reads_as_the_file_holds(bytes, std::slice::from_ref(&(7..bytes - 3)));
    }

    #[test]
    fn a_column_slice_of_every_row_reads_as_the_file_holds_it() {
        // 3000 rows of 1152 bytes, the third quarter of each: holes far below the gap.
        let (rows, width) = (3000, 1152);
        let ranges = (0..rows)
            .map(|row| row * width + 576..row * width + 864)
            .collect::<Vec<_>>();
        reads_as_the_file_holds(rows * width, &ranges);
    }

    #[test]
    fn ranges_apart_by_more_than_the_gap_and_out_of_order_read_as_the_file_holds_them() {
        let bytes = 6 * GAP as usize;
        let ranges = [
            4 * GAP as usize..4 * GAP as usize + 100,
            10..20,
            GAP as usize * 3..GAP as usize * 3 + 1,
            0..bytes,
        ];
        reads_as_the_file_holds(bytes, &ranges);
    }

    #[test]
    fn a_shard_shorter_than_its_pieces_is_refused_by_name() {
        let (file, _) = shard(1000);
        let opened = File::open(file.path()).unwrap();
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
        let opened = File::open(file.path()).unwrap();
        let shards = [Shard {
            file: &opened,
            path: file.path(),
        }];
        let mut into = vec![0_u8; 32];

        // Overlapping destination ranges.
        let overlapping = [
            Piece {
                shard: 0,
                offset: 0,
                length: 16,
                into: 0,
            },
            Piece {
                shard: 0,
                offset: 16,
                length: 16,
                into: 8,
            },
        ];
        assert!(read(&shards, &overlapping, &mut into).is_err());

        // Out-of-bounds destination.
        let oob = [Piece {
            shard: 0,
            offset: 0,
            length: 40,
            into: 0,
        }];
        assert!(read(&shards, &oob, &mut into).is_err());
    }
}
