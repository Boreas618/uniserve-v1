//! A manifest's copies as the spans of a transfer between the storage the
//! Storage Server retains ([`crate::protocol::Request::Submit`]).
//!
//! The Transfer Server knows storage only as regions the Storage Server
//! holds: every chunk is retained under its key in its bound host or device storage,
//! and each staging space of a manifest is retained under
//! [`super::Manifest::staging_key`] on its rank's GPU, so a span names the copy of
//! a key at its physical storage ([`Region::Tensor`]), wrapped in
//! [`Region::Remote`] when another host owns it. A strided copy is one span of rows
//! at its pitches for each run of rows that lies in one chunk on each side;
//! a row that crosses a chunk bound on either side splits there into spans
//! of one row. The submitter keeps the sources unchanged and the
//! destinations unread until the transfer ends.

use super::{Binding, Copy, Endpoint, Epoch, Error, Gpu, Request, Result, Side, Space, Staging};
use crate::Key;
use crate::records::Location;
use crate::transfer::{Region, Rounds, Span};

/// Derives the storage key under which a manifest's staging space is retained.
pub(super) fn staging_key(digest: &[u8; 32], staging: u32) -> Key {
    let mut hasher = crate::key::Digest::new(b"hlse-manifest-staging");
    hasher.bytes(digest);
    hasher.number(u64::from(staging));
    Key(hasher.finish())
}

/// Borrowed manifest tables needed to resolve any copy endpoint into its retained storage region.
#[derive(Clone, Copy)]
struct Locator<'m> {
    digest: &'m [u8; 32],
    gpus: &'m [Gpu],
    stagings: &'m [Staging],
    request: &'m Request,
    sources: &'m Epoch,
}

impl<'m> Locator<'m> {
    /// The region holding the byte at `offset` of `endpoint` of a rank of
    /// `side`, the offset in it, and the bytes the region holds from there
    /// on.
    fn locate(&self, side: Side, endpoint: &Endpoint, offset: u64) -> Result<(Region, u64, u64)> {
        let (epoch, gpu): (&Epoch, Option<Gpu>) = match side {
            Side::Source => (
                self.sources,
                self.sources
                    .ranks
                    .get(endpoint.rank as usize)
                    .and_then(|rank| rank.gpu),
            ),
            Side::Target => (
                &self.request.target,
                self.gpus.get(endpoint.rank as usize).copied(),
            ),
        };
        match endpoint.space {
            Space::Staging { staging } => {
                let gpu = gpu
                    .ok_or_else(|| Error::Manifest(format!("rank {} has no GPU", endpoint.rank)))?;
                let bytes = self
                    .stagings
                    .get(staging as usize)
                    .map(|staging| staging.bytes)
                    .ok_or_else(|| Error::Manifest(format!("staging {staging} does not exist")))?;
                Ok((
                    Region::Tensor {
                        key: staging_key(self.digest, staging),
                        at: Some(Location::Device { gpu }),
                    },
                    offset,
                    bytes.saturating_sub(offset),
                ))
            }
            Space::Storage { storage } => {
                let chunks = &epoch
                    .ranks
                    .get(endpoint.rank as usize)
                    .and_then(|rank| rank.storages.get(storage as usize))
                    .ok_or_else(|| Error::Manifest(format!("storage {storage} does not exist")))?
                    .chunks;
                let index = chunks.partition_point(|chunk| chunk.offset + chunk.length <= offset);
                let chunk = chunks
                    .get(index)
                    .filter(|chunk| chunk.offset <= offset)
                    .ok_or_else(|| {
                        Error::Manifest(format!(
                            "byte {offset} of storage {storage} is in no chunk"
                        ))
                    })?;
                Ok((
                    chunk.binding.region(chunk.key, gpu)?,
                    chunk.storage_offset + offset - chunk.offset,
                    chunk.offset + chunk.length - offset,
                ))
            }
        }
    }
}

/// An executable manifest viewed from one submitting host. Source locations
/// are resolved here once; consumers submit the resulting regions directly.
#[derive(Clone, Copy)]
pub struct BoundManifest<'m> {
    locator: Locator<'m>,
    copies: &'m [Copy],
    /// The rounds the copies run in ([`super::Manifest::rounds`], over `copies`).
    rounds: &'m Rounds,
}

impl<'m> BoundManifest<'m> {
    pub(super) fn new(
        digest: &'m [u8; 32],
        gpus: &'m [Gpu],
        stagings: &'m [Staging],
        (copies, rounds): (&'m [Copy], &'m Rounds),
        request: &'m Request,
        sources: &'m Epoch,
    ) -> Self {
        Self {
            locator: Locator {
                digest,
                gpus,
                stagings,
                request,
                sources,
            },
            copies,
            rounds,
        }
    }

    /// Copies as Transfer Server spans, after source conversions and
    /// before target conversions, each with the round of its copy: the
    /// rounds do not decrease along the spans, so collecting them gives a
    /// task's [`Rounds`] over its spans. Both allocations remain retained
    /// until their transfer completes.
    pub fn spans(self) -> Spans<'m> {
        Spans {
            locator: self.locator,
            copies: self.copies,
            rounds: self.rounds,
            copy: 0,
            row: 0,
            done: 0,
        }
    }
}

impl Binding {
    /// Bind a retained allocation to the region consumed by the Transfer
    /// Server. Remote regions are READ sources; targets must be local.
    pub fn region(&self, key: Key, gpu: Option<Gpu>) -> Result<Region> {
        let at = match self {
            Self::Rank => Location::Device {
                gpu: gpu.ok_or_else(|| Error::Manifest("rank storage names no GPU".into()))?,
            },
            Self::Local { at } | Self::Remote { at, .. } => *at,
        };
        let region = Region::Tensor { key, at: Some(at) };
        Ok(match self {
            // A manifest's copies between hosts (weights, a media deployment's products) take
            // NIXL; only a handoff's pages choose their transport.
            Self::Remote { endpoint, .. } => Region::Remote {
                endpoint: endpoint.clone(),
                region: Box::new(region),
                transport: hlse::kv::Transport::Nixl,
            },
            _ => region,
        })
    }
}

/// The spans of a bound manifest's copies ([`BoundManifest::spans`]).
pub struct Spans<'m> {
    locator: Locator<'m>,
    copies: &'m [Copy],
    rounds: &'m Rounds,
    /// The copy, its row and the bytes of the row done.
    copy: usize,
    row: u64,
    done: u64,
}

impl Spans<'_> {
    /// The next span of `copy`, from row `self.row` and byte `self.done` of
    /// it: as many whole rows as lie in one chunk on each side, or the part
    /// of a row up to the nearer chunk bound.
    fn span(&self, copy: &Copy) -> Result<Span> {
        let source_offset = copy.source.offset + self.row * copy.source_pitch + self.done;
        let target_offset = copy.target.offset + self.row * copy.target_pitch + self.done;
        let (source, source_at, source_left) =
            self.locator
                .locate(Side::Source, &copy.source, source_offset)?;
        let (destination, destination_at, destination_left) =
            self.locator
                .locate(Side::Target, &copy.target, target_offset)?;
        if self.done == 0 && copy.length <= source_left && copy.length <= destination_left {
            // Whole rows: row `r` from here lies in both chunks while
            // `r * pitch + length` fits what each holds from here.
            let left = copy.rows - self.row;
            let fitting = |held: u64, pitch: u64| match pitch {
                0 => left,
                pitch => ((held - copy.length) / pitch + 1).min(left),
            };
            let rows = fitting(source_left, copy.source_pitch)
                .min(fitting(destination_left, copy.target_pitch));
            return Ok(Span {
                source,
                source_offset: source_at,
                destination,
                destination_offset: destination_at,
                bytes: copy.length,
                rows,
                source_pitch: if rows > 1 { copy.source_pitch } else { 0 },
                destination_pitch: if rows > 1 { copy.target_pitch } else { 0 },
            });
        }
        let bytes = (copy.length - self.done)
            .min(source_left)
            .min(destination_left);
        if bytes == 0 {
            return Err(Error::Manifest("a copy reaches past its region".into()));
        }
        Ok(Span {
            source,
            source_offset: source_at,
            destination,
            destination_offset: destination_at,
            bytes,
            rows: 1,
            source_pitch: 0,
            destination_pitch: 0,
        })
    }
}

impl Iterator for Spans<'_> {
    /// The round of the span's copy, and the span.
    type Item = Result<(u32, Span)>;

    fn next(&mut self) -> Option<Self::Item> {
        let copy = *self.copies.get(self.copy)?;
        // The copy's round: one past every round that starts at or before it.
        let round = self
            .rounds
            .0
            .partition_point(|&start| start as usize <= self.copy) as u32;
        let span = self.span(&copy);
        match &span {
            // Whole rows advance the row; a part of a row advances within
            // it.
            Ok(span) if self.done == 0 && span.bytes == copy.length => {
                self.row += span.rows;
            }
            Ok(span) => {
                self.done += span.bytes;
                if self.done == copy.length {
                    self.done = 0;
                    self.row += 1;
                }
            }
            // A failed span ends the iteration after reporting it.
            Err(_) => {
                self.copy = self.copies.len();
                return Some(span.map(|span| (round, span)));
            }
        }
        if self.row == copy.rows {
            self.row = 0;
            self.copy += 1;
        }
        Some(span.map(|span| (round, span)))
    }
}
