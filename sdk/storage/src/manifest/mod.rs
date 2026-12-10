//! Copy manifests: how derived state held under one parallel configuration
//! becomes the derived state another configuration needs.
//!
//! Every derived state (a weight, a page of attention state) is described
//! in three layers, the first two declared by the model library:
//!
//! - the logical tensor: its global shape and what each dimension indexes;
//! - its distribution: which index region of it each GPU holds, any number
//!   of GPUs holding the same region ([`region`], [`layout::Logical`]);
//! - its encoding on each GPU: where each held element lies in the bytes
//!   of a storage ([`layout::Field`], [`layout::Encoding`]).
//!
//! A [`Manifest`] is computed once per pair of epochs, the source epoch
//! that holds the state and the target epoch that needs it, from both
//! epochs' storage layouts and chunk keys ([`Epoch`]), the GPUs the target
//! may use and the bandwidth of every link between them ([`Request`]):
//!
//! 1. For each target rank and GPU, the bytes the GPU already holds of the
//!    regions the rank needs; the target ranks take the GPUs that maximize
//!    those bytes, and among those the assignment whose busiest link
//!    finishes first.
//! 2. A target chunk whose key a source chunk on the same GPU holds is
//!    mapped read-only ([`Mapping`]): same key, same bytes, granularity
//!    bounds on both sides.
//! 3. Every other region a target chunk holds is divided into blocks that
//!    lie wholly inside or outside each source's region, and the blocks are
//!    divided among the sources that hold them, at row granularity, so that
//!    the copies finish earliest: the least time in which every link carries
//!    its bytes at its bandwidth and every end its outgoing and incoming
//!    bytes at its egress and ingress ([`Request::ends`]), a source on the
//!    same GPU being a link of its own (`sources`).
//! 4. Each block becomes byte copies through both sides' encodings
//!    ([`Copy`](struct@Copy), strided rows where a dimension repeats with a constant
//!    pitch, merged where adjacent). A field whose encoding is not affine
//!    moves in its canonical encoding: the source converts its group to a
//!    staging space, the target converts its staging space back
//!    ([`Conversion`]); a source of the same encoding and region instead
//!    copies the bytes as they are.
//! 5. Padding the target holds is zeroed ([`Fill`]); regions no source
//!    holds are reported ([`Missing`]) for the target to load.
//!
//! A request's context is described in the same vocabulary ([`pages`]):
//! each field of each layer one storage whose chunks are its pages, so that
//! pages of one size map onto pages of another and E4M3 pages, whose
//! scales are a field of the page, convert to and from the element type the
//! model computes them in through their canonical form. Weights, a running
//! request's pages and recurrent states, and a committed block of the
//! prefix cache thus move by one mapping: the copy manifest.
//!
//! Participating workers consume one concrete manifest. [`BoundManifest::spans`]
//! turns the copies into the spans of a transfer between the chunks the
//! Storage Server retains ([`crate::protocol::Request::Submit`]), which
//! its Transfer Server executes. The source epoch of weights is what the
//! manifests an epoch retains name ([`weights::sources`]).

pub mod budget;
pub mod cache;
mod compute;
mod encode;
pub mod gap;
pub mod layout;
pub mod pages;
mod program;
pub mod region;
mod rounds;
mod sources;
mod tasks;
#[cfg(test)]
mod tests;
pub mod weights;

/// The hasher of the maps keyed by tensor names: a model of one module an expert names over a
/// million fields by names of a hundred bytes and more, which a cost computation and a selection
/// of retained sources each look up, so a name is hashed at memory speed rather than by SipHash.
/// The names are the system's own, so no lookup needs SipHash's resistance to chosen keys.
pub type Names = foldhash::fast::RandomState;

use serde::{Deserialize, Serialize};

pub use gap::{GapReport, GapRow, MigrationTiming};
pub use layout::{Canonical, Encoding, Field, Logical, Piece, Segment, StorageLayout};
pub use region::IndexRange;
pub use rounds::schedule_spans;
pub use tasks::{BoundManifest, Spans};

use crate::Key;
use crate::records::Location;
use crate::transfer::{EndBandwidth, LinkBandwidth, LinkEnd, PoolBandwidth, RowBandwidth};

pub use crate::error::{Error, Result};

/// One chunk of a storage: its bytes and the key its storage is retained
/// under.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Chunk {
    pub offset: u64,
    pub length: u64,
    pub key: Key,
    /// First byte within the retained allocation. Logical cache pages can
    /// borrow several regions of the same retained plane segment.
    pub storage_offset: u64,
    pub binding: Binding,
}

/// Where retained bytes reside, relative to the Transfer Server executing
/// this request. Rank storage follows the rank's assigned GPU; host
/// staging and remote sources carry an explicit physical location.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum Binding {
    Rank,
    Local { at: Location },
    Remote { endpoint: String, at: Location },
}

impl Binding {
    /// The physical storage owning these bytes. GPU UUIDs have global
    /// identity; host allocations keep their local or remote endpoint.
    pub fn end(&self, gpu: Option<Gpu>) -> Result<LinkEnd> {
        match self {
            Self::Rank => gpu
                .map(|gpu| LinkEnd::Device { gpu })
                .ok_or_else(|| Error::Manifest("rank storage names no GPU".into())),
            Self::Local {
                at: Location::Host { .. },
            } => Ok(LinkEnd::Host),
            Self::Local {
                at: Location::Device { gpu },
            } => Ok(LinkEnd::Device { gpu: *gpu }),
            Self::Remote {
                at: Location::Device { gpu },
                ..
            } => Ok(LinkEnd::Device { gpu: *gpu }),
            Self::Remote {
                endpoint,
                at: Location::Host { .. },
            } => Ok(LinkEnd::Remote {
                endpoint: endpoint.clone(),
                gpu: None,
            }),
        }
    }
}

/// One storage of a rank: its layout and its chunks.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Storage {
    pub layout: StorageLayout,
    pub chunks: Vec<Chunk>,
}

impl Storage {
    /// A storage of `layout` in the chunks [`StorageLayout::chunks`] cuts
    /// for `degrees` at `granularity`, keyed with `fingerprint`
    /// ([`StorageLayout::chunk_key`]).
    pub fn chunked(
        layout: StorageLayout,
        granularity: u64,
        degrees: &[u64],
        fingerprint: &dyn Fn(&str) -> Option<[u8; 32]>,
    ) -> Result<Self> {
        layout.validate()?;
        let chunks = layout
            .chunks(granularity, degrees)
            .into_iter()
            .map(|window| {
                Ok(Chunk {
                    key: layout.chunk_key(&window, fingerprint)?,
                    offset: window.start,
                    length: window.end - window.start,
                    storage_offset: 0,
                    binding: Binding::Rank,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { layout, chunks })
    }

    /// A storage of `layout` held in pages of `page_bytes` each, as a page
    /// pool's slots hold it: the pages up to the one its last byte lies in,
    /// every page a chunk keyed with `fingerprint`
    /// ([`StorageLayout::chunk_key`]). A page's key thus names the logical
    /// regions its bytes hold and where they lie in it, so a page that two
    /// parallel configurations lay out alike has one key in both, and pages
    /// that hold anything else have others. A layout whose bytes end with
    /// the last byte a field holds leaves no page that holds nothing.
    ///
    /// Fails when the layout declares itself inconsistently or the pages
    /// have no bytes, or when a field's source has no fingerprint.
    pub fn paged(
        layout: StorageLayout,
        page_bytes: u64,
        fingerprint: &dyn Fn(&str) -> Option<[u8; 32]>,
    ) -> Result<Self> {
        layout.validate()?;
        if page_bytes == 0 {
            return Err(Error::Manifest("pages of no bytes hold no storage".into()));
        }
        let pages = layout.bytes.div_ceil(page_bytes);
        let chunks = (0..pages)
            .map(|page| {
                let window = page * page_bytes..(page + 1) * page_bytes;
                Ok(Chunk {
                    key: layout.chunk_key(&window, fingerprint)?,
                    offset: window.start,
                    length: page_bytes,
                    storage_offset: 0,
                    binding: Binding::Rank,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { layout, chunks })
    }
}

/// A GPU, by its UUID, as the Storage Server and the Transfer Server name
/// it.
pub type Gpu = [u8; 16];

/// One rank of an epoch.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rank {
    /// The rank's execution GPU; `None` for a target rank whose GPU is
    /// assigned by the manifest. Each chunk separately binds its storage.
    pub gpu: Option<Gpu>,
    pub storages: Vec<Storage>,
}

/// The ranks of one epoch under one parallel configuration.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Epoch {
    pub ranks: Vec<Rank>,
}

impl Storage {
    /// Whether this storage of a rank on `gpu` and `other` of a rank on
    /// `other_gpu` are one numerical storage in one physical storage. A
    /// GPU's local and remote bindings are views of one allocation, while
    /// host endpoints remain distinct.
    fn same_as(&self, gpu: Option<Gpu>, other: &Self, other_gpu: Option<Gpu>) -> bool {
        self.layout == other.layout
            && self.chunks.len() == other.chunks.len()
            && self.chunks.iter().zip(&other.chunks).all(|(x, y)| {
                x.offset == y.offset
                    && x.length == y.length
                    && x.key == y.key
                    && x.storage_offset == y.storage_offset
                    && x.binding.end(gpu).ok() == y.binding.end(other_gpu).ok()
            })
    }
}

impl Epoch {
    /// Whether the same ordered ranks retain the same numerical storage
    /// in the same physical storage (`Storage::same_as`).
    pub fn same_storage(&self, other: &Self) -> bool {
        self.ranks.len() == other.ranks.len()
            && self.ranks.iter().zip(&other.ranks).all(|(one, two)| {
                one.gpu == two.gpu
                    && one.storages.len() == two.storages.len()
                    && one
                        .storages
                        .iter()
                        .zip(&two.storages)
                        .all(|(a, b)| a.same_as(one.gpu, b, two.gpu))
            })
    }

    /// Whether a rank on `gpu` of this epoch holds `storage` of a rank on
    /// that GPU of another reading.
    fn holds(&self, gpu: Option<Gpu>, storage: &Storage) -> bool {
        self.ranks
            .iter()
            .filter(|rank| rank.gpu == gpu)
            .flat_map(|rank| &rank.storages)
            .any(|own| own.same_as(gpu, storage, gpu))
    }

    /// The storages of this epoch that every one of `others` holds too, in
    /// this epoch's order and with its bindings; a rank left without
    /// storages is dropped. Readings of retained sources taken at other
    /// times or from other hosts list other storages and bind them from
    /// their own host; the ranks that compute one manifest together compute it
    /// from this one epoch, which each of them binds ([`Epoch::reading_of`]).
    pub fn common<'a>(&self, others: impl IntoIterator<Item = &'a Epoch> + Clone) -> Epoch {
        let ranks = self
            .ranks
            .iter()
            .map(|rank| Rank {
                gpu: rank.gpu,
                storages: rank
                    .storages
                    .iter()
                    .filter(|storage| {
                        others
                            .clone()
                            .into_iter()
                            .all(|other| other.holds(rank.gpu, storage))
                    })
                    .cloned()
                    .collect(),
            })
            .filter(|rank| !rank.storages.is_empty())
            .collect();
        Epoch { ranks }
    }

    /// This reading's storages that `source` names, in `source`'s order and
    /// with this reading's bindings: the source epoch a manifest computed from
    /// `source` binds on this reader's host ([`Manifest::bind`]). `None` when
    /// this reading lacks one of them.
    pub fn reading_of(&self, source: &Epoch) -> Option<Epoch> {
        let ranks = source
            .ranks
            .iter()
            .map(|rank| {
                let storages = rank
                    .storages
                    .iter()
                    .map(|storage| {
                        self.ranks
                            .iter()
                            .filter(|own| own.gpu == rank.gpu)
                            .flat_map(|own| &own.storages)
                            .find(|own| own.same_as(rank.gpu, storage, rank.gpu))
                            .cloned()
                    })
                    .collect::<Option<Vec<_>>>()?;
                Some(Rank {
                    gpu: rank.gpu,
                    storages,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Epoch { ranks })
    }
}

/// What a manifest is computed from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Request {
    pub source: Epoch,
    pub target: Epoch,
    /// The GPUs the target epoch's ranks may take, at least one per rank.
    pub gpus: Vec<Gpu>,
    /// The bandwidth of every physical storage link, as the host's Transfer
    /// Server reports it from its host's calibration (the listing's `transfer.links`): from
    /// its start for the links within its host, from their first use for the links from
    /// another host's device or host storage (over the NVLink fabric, or READ). A copy within
    /// one GPU takes the link from it to itself. A block copies only over a
    /// measured link, which the Transfer Server copies by: a block no source
    /// reaches over one is [`Missing`], and a chunk the target's GPU retains
    /// already is mapped whatever is measured.
    pub links: Vec<LinkBandwidth>,
    /// What each end sustains over all of its links at once, as the host's Transfer Server
    /// reports it (the listing's `transfer.ends`): the copies leaving an end share its egress,
    /// and those entering it, from any other storage, its ingress. An end none is stated for is
    /// bounded by its links alone, as another host's ends are.
    pub ends: Vec<EndBandwidth>,
    /// The fixed cost of one transfer task, in nanoseconds, as the host's Storage Server timed
    /// it (the listing's `transfer.task_ns`): the manifest's copies run as one task on each
    /// host, which pays it once however many links it copies over.
    pub task_ns: u64,
    /// The pools of links that share one rate across ends, as the host's Transfer Server reports
    /// them (the listing's `transfer.pools`): the copies over a pool's links together move at
    /// most its rate, besides each link's bandwidth and each end's egress, ingress and duplex. A
    /// host whose platform no hardware plugin describes states none.
    #[serde(default)]
    pub pools: Vec<PoolBandwidth>,
    /// The rate pitched copies reach on each class of links, by row width (the listing's
    /// `transfer.rows`): a copy of rows at a pitch holds its link for its bytes over the link's
    /// bandwidth times the share its row width reaches ([`RowBandwidth::efficiency`]). A class
    /// none is stated for copies rows at its links' bandwidth.
    #[serde(default)]
    pub rows: Vec<RowBandwidth>,
}

impl Request {
    /// The compact canonical SHA-256 digest of everything the manifest is computed from.
    pub fn digest(&self) -> Result<[u8; 32]> {
        Ok(encode::request_digest(self))
    }
}

/// What placing each target rank on each GPU of a [`Request`] costs, the two criteria of the GPU
/// assignment (module documentation, step 1): row `rank`, column `gpu` in the request's order of
/// `gpus`. A placement of the target's ranks is chosen from these alone ([`place`]), so the
/// process that states a target's ranks can hand them to the one that places them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Costs {
    /// The bytes of the rank's regions that sources on the GPU already hold.
    pub local: Vec<Vec<u64>>,
    /// The seconds the busiest link into the GPU takes to carry the rest of the rank's regions
    /// that sources hold elsewhere, at the measured bandwidths.
    pub seconds: Vec<Vec<f64>>,
}

impl Costs {
    /// The bytes the ranks find on their GPUs under `placement` (each rank's index of its GPU).
    pub fn local_bytes(&self, placement: &[usize]) -> u64 {
        self.local
            .iter()
            .zip(placement)
            .filter_map(|(row, gpu)| row.get(*gpu))
            .sum()
    }

    /// The link seconds the ranks spend under `placement`, summed over the ranks as the GPU
    /// assignment weighs them.
    pub fn seconds(&self, placement: &[usize]) -> f64 {
        self.seconds
            .iter()
            .zip(placement)
            .filter_map(|(row, gpu)| row.get(*gpu))
            .sum()
    }
}

/// The GPU assignment of the most bytes the ranks find on their GPUs, and among those of the
/// least link time: for each rank of `costs`, the index of its GPU, every rank on a GPU of its
/// own. The exact optimum of one Hungarian solve, the assignment [`Manifest::compute`] makes of a
/// target whose ranks name no GPU.
///
/// # Errors
///
/// Fails when the costs are not one entry per rank and GPU, name fewer GPUs than ranks, or exceed
/// 128-bit arithmetic.
pub fn place(costs: &Costs) -> Result<Vec<usize>> {
    compute::place(costs)
}

/// A target chunk mapped read-only from the source chunk of the same key
/// on the same GPU.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Mapping {
    pub rank: u32,
    pub storage: u32,
    pub chunk: u32,
    pub key: Key,
    pub source_rank: u32,
    pub source_storage: u32,
    pub source_chunk: u32,
}

/// Where a copy reads or writes, on its side's rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum Space {
    /// A storage of the rank.
    Storage { storage: u32 },
    /// The staging bytes of [`Manifest::stagings`] entry `staging`.
    Staging { staging: u32 },
}

/// A byte position of one side's rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Endpoint {
    pub rank: u32,
    pub space: Space,
    pub offset: u64,
}

/// `rows` copies of `length` bytes from the source epoch to the target
/// epoch, row `r` from `source.offset + r * source_pitch` to
/// `target.offset + r * target_pitch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Copy {
    pub source: Endpoint,
    pub target: Endpoint,
    pub length: u64,
    pub rows: u64,
    pub source_pitch: u64,
    pub target_pitch: u64,
}

impl Copy {
    /// The bytes the copy moves.
    pub fn bytes(&self) -> u64 {
        self.length * self.rows
    }
}

/// Which epoch a staging space or conversion belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Source,
    Target,
}

/// Bytes a rank holds a field group in, in the group's canonical encoding.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Staging {
    pub side: Side,
    pub rank: u32,
    /// The field group (`Encoding::Encoded::group`).
    pub group: String,
    pub bytes: u64,
}

/// One field of a rank's storage participating in a [`Conversion`], identified by its
/// storage and field indices in that rank's layout (multiple encoded groups or regions within
/// one storage may share the same logical tensor name).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ConversionField {
    pub storage: u32,
    pub field: u32,
}

/// A conversion of a field group between its encoding and its canonical
/// encoding in a staging space: a source converts to canonical before the
/// copies read the staging space, a target converts from canonical after
/// the copies wrote it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Conversion {
    pub staging: u32,
    /// The encoding the group's fields are stored in.
    pub encoding: String,
    /// The fields of the group, each by its storage and field index on its side's rank.
    pub fields: Vec<ConversionField>,
}

/// `rows` runs of `length` zero bytes of a target storage, row `r` at
/// `offset + r * pitch`: padding the target holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Fill {
    pub rank: u32,
    pub storage: u32,
    pub offset: u64,
    pub length: u64,
    pub rows: u64,
    pub pitch: u64,
}

/// A region of a target field no source gives the target: the target loads it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Missing {
    pub rank: u32,
    pub storage: u32,
    pub tensor: String,
    pub logical: Vec<IndexRange>,
    pub reason: Reason,
}

/// Why a region is [`Missing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    /// No source holds the region in a form the target can take.
    Absent,
    /// Sources hold the region, but no link the request states reaches the target from any of
    /// them: a host whose transfer calibration timed no path between them.
    Unreachable,
}

/// The bytes a manifest moves over one link and their estimated time: the time its copies hold
/// the link, each copy's bytes over the link's bandwidth times the share its row width reaches
/// ([`Request::rows`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinkLoad {
    pub source: LinkEnd,
    pub target: LinkEnd,
    pub bytes: u64,
    pub seconds: f64,
}

/// How a target epoch obtains the state a source epoch holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// The digest of the request the manifest was computed from.
    pub request: [u8; 32],
    /// Each target rank's GPU.
    pub gpus: Vec<Gpu>,
    pub mappings: Vec<Mapping>,
    pub stagings: Vec<Staging>,
    /// Conversions of source groups to canonical, before the copies.
    pub encodes: Vec<Conversion>,
    pub copies: Vec<Copy>,
    /// The rounds the copies run in, in their order ([`crate::transfer::Rounds`], over the
    /// copies): permutation rounds of the copies between GPUs, each GPU sending to one GPU and
    /// receiving from one in a round, the other copies cut across the rounds by their durations
    /// (`rounds`).
    #[serde(default)]
    pub rounds: crate::transfer::Rounds,
    /// Conversions of target groups from canonical, after the copies.
    pub decodes: Vec<Conversion>,
    pub fills: Vec<Fill>,
    pub missing: Vec<Missing>,
    pub links: Vec<LinkLoad>,
    /// The seconds the copies take: a task's fixed cost ([`Request::task_ns`]) and the time in
    /// which every link, end and pool carries its bytes at its measured rate, the largest of
    /// each link's time ([`LinkLoad::seconds`]), each end's outgoing, incoming, and outgoing and
    /// incoming bytes together over its egress, ingress and duplex ([`Request::ends`]), and each
    /// pool's bytes over its rate ([`Request::pools`]); zero when nothing is copied. No division of the blocks among their sources finishes earlier,
    /// but by the rounding of the division to whole rows (`sources`).
    pub makespan: f64,
    /// The least seconds any division of the blocks among their sources takes over the measured
    /// links, ends and pools: the optimum of the division's linear program (`sources`), before
    /// the task's fixed cost, the cut of the division at whole rows and the rounds' order. What a
    /// migration's measured time is compared with.
    #[serde(default)]
    pub bound: f64,
    /// The seconds the plan predicts its copies take as it orders them: the task's fixed cost,
    /// then the longer of the division's time over every link, end and pool (the makespan
    /// without the fixed cost) and the rounds' durations in sum (`rounds`); zero when nothing
    /// is copied.
    #[serde(default)]
    pub predicted: f64,
    /// How long computing the manifest took, which an update waits for before its first copy.
    /// None for a manifest a previous image computed and retained.
    #[serde(default)]
    pub planning: Planning,
    /// The digest of everything above but the links, the makespan and the planning times.
    pub digest: [u8; 32],
}

/// The seconds each stage of a manifest's computation took, on the host that computed it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Planning {
    /// Choosing each target rank's GPU: the bytes each GPU holds of each rank's regions, the
    /// time each rank's inbound copies take on each GPU, and the assignment; zero when the
    /// target ranks run on their GPUs already.
    pub assignment_seconds: f64,
    /// Matching every target region against the source regions of its tensor: the mappings,
    /// the conversions and the blocks the copies divide.
    #[serde(default)]
    pub regions_seconds: f64,
    /// Dividing the blocks among their sources: the linear programs of `sources`.
    pub sources_seconds: f64,
    /// Decomposing the copies between GPUs into permutation rounds (`rounds`).
    #[serde(default)]
    pub rounds_seconds: f64,
    /// Cutting the divided blocks into copies at chunk bounds and whole rows.
    #[serde(default)]
    pub copies_seconds: f64,
    /// Digesting the request and the manifest, which name it to every rank and host.
    #[serde(default)]
    pub digest_seconds: f64,
    /// The whole computation, from the request to the digest.
    pub seconds: f64,
}

impl Manifest {
    /// Compute the manifest of `request`.
    pub fn compute(request: &Request) -> Result<Self> {
        compute::compute(request)
    }

    /// Verifies this manifest against `request` using the Verus-verified transfer plan checker
    /// (`hlse_core::transfer_plan::check_plan`).
    pub fn verify(&self, request: &Request) -> Result<()> {
        compute::verify(request, self)
    }

    /// What placing each rank of `request`'s target on each of its GPUs costs, whatever GPUs the
    /// target's ranks name: what [`place`] chooses a placement from.
    ///
    /// # Errors
    ///
    /// Fails when the request's layouts are inconsistent.
    pub fn costs(request: &Request) -> Result<Costs> {
        compute::costs(request)
    }

    /// The compact canonical SHA-256 digest of everything the manifest directs.
    pub fn compute_digest(&self) -> Result<[u8; 32]> {
        Ok(encode::manifest_digest(self))
    }

    /// The key a staging space of the manifest is retained under.
    pub fn staging_key(&self, staging: u32) -> Key {
        tasks::staging_key(&self.digest, staging)
    }

    /// Bind this manifest to the source allocations visible to the submitting
    /// host. `sources` must describe the same ranks, layouts and retained
    /// chunks as `request.source`, in the same order; only their transport
    /// bindings may differ. GPU assignments and numerical copies stay fixed.
    pub fn bind<'m>(&'m self, request: &'m Request, sources: &'m Epoch) -> BoundManifest<'m> {
        BoundManifest::new(
            &self.digest,
            &self.gpus,
            &self.stagings,
            (&self.copies, &self.rounds),
            request,
            sources,
        )
    }

    /// The bytes the copies move.
    pub fn copied_bytes(&self) -> u64 {
        self.copies.iter().map(Copy::bytes).sum()
    }

    /// Peak conversion scratch on a receiver. Groups execute serially:
    /// one destination canonical form, one source's gathered fields and
    /// canonical form. Numerical conversion writes these borrowed buffers
    /// directly, without additional device allocations.
    pub fn conversion_bytes(&self, request: &Request, rank: u32, granularity: u64) -> u64 {
        let mut peak = 0;
        for copy in self.copies.iter().filter(|copy| copy.target.rank == rank) {
            let mut bytes = 0;
            for (side, endpoint) in [(Side::Source, copy.source), (Side::Target, copy.target)] {
                let Space::Staging { staging } = endpoint.space else {
                    continue;
                };
                let staging = &self.stagings[staging as usize];
                let epoch = match side {
                    Side::Source => &request.source,
                    Side::Target => &request.target,
                };
                bytes += staging.bytes.div_ceil(granularity) * granularity;
                if side == Side::Source {
                    let mut stored = 0u64;
                    for field in epoch.ranks[staging.rank as usize].storages.iter()
                        .flat_map(|storage| &storage.layout.fields)
                        .filter(|field| matches!(&field.encoding, Encoding::Encoded { group, .. } if group == &staging.group))
                    {
                        let extent = field.bytes();
                        stored = stored.next_multiple_of(FIELD_ALIGNMENT) + extent.end - extent.start;
                    }
                    bytes += stored.div_ceil(granularity) * granularity;
                }
            }
            peak = peak.max(bytes);
        }
        peak
    }
}

/// Device global-memory alignment (in bytes) applied between packed conversion staging fields.
pub const FIELD_ALIGNMENT: u64 = 256;
