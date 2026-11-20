//! Video request validation and cross-process product crossing layout.

use crate::runner::decoder::RoundConfig;
use proto::request::DiffusionRequest;
use storage::runtime::{GroupId, OwnerId};
use uniserve::video::{Phase, Product};

use super::group::{WorkerGroup, captured, decoder_block, products, total};
use super::{Request, Scheduler};

/// A video request against the deployment, and the sizes of its blocks.
impl Scheduler {
    /// Checks a video request against the deployment (SD §7.2 "Validation of a video request";
    /// `S/admission.rs:590-609`, `S/graph.rs:140-256`), in this order, refusing it with the
    /// message of the first rule it breaks:
    ///
    /// - the request's own consistency (`DiffusionRequest::validate`);
    /// - a group serves every phase that produces the artifact, `Mux` among them;
    /// - a group denoises, with a positive number of steps;
    /// - a conditioned request finds a group that reads its conditions;
    /// - each extent of its products fits the protocol's `u32` dimensions;
    /// - a group that denoises captured a shape that holds it and states the bytes of every
    ///   product kind there.
    ///
    /// # Errors
    ///
    /// The message the request is rejected with as `Invalid`.
    pub(super) fn validate_video(&self, video: &DiffusionRequest) -> Result<(), String> {
        video.validate().map_err(|error| error.to_string())?;
        let served = |phase: Phase| {
            self.groups
                .iter()
                .any(|group| group.serves(phase.name()))
        };

        let produces = [
            Phase::TextEncode,
            Phase::LatentPrepare,
            Phase::VideoDecode,
            Phase::AudioDecode,
            Phase::VideoEncode,
            Phase::AudioEncode,
            Phase::Mux,
        ];
        if !produces.into_iter().all(served) {
            return Err("worker does not provide the video media stages".to_owned());
        }
        let denoisers = || {
            self.groups.iter().filter(|group| {
                group.serves(Phase::Denoise.name()) && group.capacity.denoise_steps > 0
            })
        };
        if denoisers().next().is_none() {
            return Err("worker reports no video denoiser".to_owned());
        }

        // The text encoder and the latent preparation encode the conditions inside their calls:
        // only their read is a phase of its own.
        if !video.conditions.is_empty() && !served(Phase::MediaRead) {
            return Err("the deployment's denoiser takes no conditions".to_owned());
        }

        let extents = [
            (
                "condition pixels",
                total(video, |condition| condition.pixel_bytes / 3),
            ),
            (
                "condition samples",
                total(video, |condition| condition.audio_samples),
            ),
            (
                "vision patches",
                total(video, |condition| condition.vision_patches),
            ),
        ];
        if let Some((quantity, _)) = extents
            .into_iter()
            .find(|(_, extent)| u32::try_from(*extent).is_err())
        {
            return Err(format!(
                "the request's {quantity} exceed the protocol's extents"
            ));
        }

        if !denoisers().any(|group| captured(group, video).is_some()) {
            let sampling = &video.sampling;
            return Err(format!(
                "loaded media stages cannot hold the request: no captured denoising shape holds \
                 {} frames at {}x{} with {} prompt rows and {} condition rows",
                sampling.num_frames,
                sampling.width,
                sampling.height,
                video.prompt_token_ids.len(),
                sampling.condition_rows
            ));
        }
        Ok(())
    }
}

/// A video request's crossings (SD §3.3, §4.1; BP §15 "A product read in another process"): a
/// product block lies in the product buffers of the ranks that back it, each main process's ranks
/// reach those of their process alone, and a group that reads a block in a process its writer did
/// not write it in receives it by a `Replicate`, which a Transfer Server runs between the two
/// processes' memories. The scheduler asks for it once the writing call's output is applied,
/// stamped by the executors of the groups that may hold the block's entry, and offers the reading
/// call only once it was responded to with `Replicated`.
impl Scheduler {
    /// The crossings the calls of `request`, as it is placed, wait for, none of them asked
    /// (`Request::crossings`): per declared result its writer writes in one memory
    /// ([`Scheduler::writer_region`]), the group placed for the phase that reads its kind
    /// ([`products`]), when that group reads the class in another memory too.
    pub(super) fn crossings_of(&self, request: &Request) -> Vec<(u32, GroupId, u8, Option<bool>)> {
        let mut crossings = Vec::new();
        for (at, (_, kind)) in (0u32..).zip(request.declared(&self.groups)) {
            let Some(reader) = products(&self.groups).get(kind).map(|spec| spec.reader) else {
                continue;
            };
            let reading = request
                .placement
                .get(reader.name())
                .copied()
                .and_then(|id| self.group(id));
            let (Some(class), Some(group)) = (self.kv.product_class(kind, &self.groups), reading)
            else {
                continue;
            };
            let Some(from) = self.writer_region(request, at, kind) else {
                continue;
            };
            let (Some(written), Some(number)) =
                (self.region_memory(from), self.kv.region_number(from))
            else {
                continue;
            };
            let elsewhere = self.reading_memories(group, class);
            if elsewhere.iter().any(|memory| *memory != written) {
                crossings.push((at, group.id(), number, None));
            }
        }
        crossings
    }

    /// The region (an index into the session's regions) of the run the writer of `request`'s
    /// declared result `at`, of product kind `kind`, writes it in, where it writes it in one
    /// memory (SD §3.3): an encoded unit in the process of the rank that decodes its unit, whose
    /// host work encodes it there; the conditioning in its one run, its group's first text
    /// encoder rank's; the condition media, the vision pixels and the audio samples in the run of
    /// the writing group's first rank that serves the writing phase, where its call runs. `None`
    /// for the latents, the video units and the splice tails, each read in the process whose
    /// ranks wrote it (by the decoders of each denoising process, by the encode of the process
    /// that decoded each unit, inside the decode call), and where the layout does not tell the
    /// run.
    pub(super) fn writer_region(&self, request: &Request, at: u32, kind: usize) -> Option<u8> {
        let spec = *products(&self.groups).get(kind)?;
        let phase = spec.writer;
        let class = self.kv.product_class(kind, &self.groups)?;
        let writer = self.group(*request.placement.get(phase.name())?)?;
        let regions = writer.regions(class);
        match spec.product {
            Product::VideoLatents
            | Product::AudioLatents
            | Product::VideoUnits
            | Product::VideoTail => None,
            Product::EncodedUnits => {
                let unit = at.checked_sub(request.result(spec.product, 0, &self.groups)?)?;
                let decoder = self.group(*request.placement.get(Phase::VideoDecode.name())?)?;
                let block = decoder_block(&self.groups, &decoder.config)?;
                // The rounds' deal, by the ranks' positions in the decoder group.
                let ranks = block.ranks.iter().map(|&rank| u32::try_from(rank));
                let round = RoundConfig {
                    ranks: ranks.collect::<Result<_, _>>().ok()?,
                    units: u32::try_from(block.rank_units()).ok()?,
                };
                let rank = usize::try_from(round.rank_of(unit)?).ok()?;
                let memory = self.rank_memory(decoder, rank)?;
                regions
                    .iter()
                    .copied()
                    .find(|&region| self.region_memory(region) == Some(memory))
            }
            _ if regions.len() == 1 => regions.first().copied(),
            _ => {
                // A group's regions of a class it writes on every rank are its ranks' product
                // buffers, in rank order.
                let ranks = writer.config.ranks.len();
                let serving = (0..ranks).find(|&position| {
                    writer
                        .positions
                        .get(position)
                        .is_some_and(|phases| phases.contains(&phase))
                });
                let position = serving.filter(|_| regions.len() == ranks).unwrap_or(0);
                regions.get(position).copied()
            }
        }
    }

    /// The memory of the product buffer of the rank at `position` of `group`: its region among
    /// the group's regions of a product class its phases write on every rank, one per rank in
    /// rank order (`crate::process::ranks::layout`). `None` when it writes no such class or the
    /// region lies in every memory that maps it.
    fn rank_memory(&self, group: &WorkerGroup, position: usize) -> Option<&str> {
        let ranks = group.config.ranks.len();
        let regions = (0..products(&self.groups).len())
            .filter(|&kind| group.serves(products(&self.groups)[kind].writer.name()))
            .filter_map(|kind| self.kv.product_class(kind, &self.groups))
            .map(|class| group.regions(class))
            .find(|regions| regions.len() == ranks)?;
        self.region_memory(*regions.get(position)?)
    }

    /// The memory region `region` (an index into the session's regions) lies in, a rank's
    /// product buffer's main process; `None` for a region whose units exist in every memory that
    /// maps it.
    fn region_memory(&self, region: u8) -> Option<&str> {
        self.kv.region_memory(region)
    }

    /// The memories `group` reads blocks of `class` in: those of its regions and its receiving
    /// regions of the class.
    fn reading_memories(&self, group: &WorkerGroup, class: u8) -> Vec<&str> {
        let receives = group.layout.receives.get(usize::from(class));
        let receives = receives.map_or(&[][..], Vec::as_slice);
        let mut memories: Vec<&str> = group
            .regions(class)
            .iter()
            .chain(receives)
            .filter_map(|&region| self.region_memory(region))
            .collect();
        memories.sort_unstable();
        memories.dedup();
        memories
    }

    /// Per receiving region (an index into the session's regions), the units the crossing of
    /// `request`'s declared result `at` into `group`, read from the run in region `from` (by its
    /// number), takes there (BP §11 `Replicate`): in each memory the group reads the class in
    /// where the block has no run, a run of the block's bytes in the group's receiving region
    /// there. The block's runs lie in its writer group's regions of the class and in `from`.
    pub(super) fn receiving(
        &self,
        request: &Request,
        (at, group, from): (u32, GroupId, u8),
    ) -> Vec<(usize, u32)> {
        let mut taken = Vec::new();
        let Some(&(phase, kind)) = request.declared(&self.groups).get(at as usize) else {
            return taken;
        };
        let writer = request
            .placement
            .get(phase.name())
            .copied()
            .and_then(|id| self.group(id));
        let (Some(class), Some(reader), Some(writer)) = (
            self.kv.product_class(kind, &self.groups),
            self.group(group),
            writer,
        ) else {
            return taken;
        };
        let from = self
            .kv
            .region_index(from)
            .and_then(|index| u8::try_from(index).ok());
        let Some((from, written)) = from.and_then(|from| Some((from, self.region_memory(from)?)))
        else {
            return taken;
        };

        // The block's bytes: its units of its writer's region, as its admission sized it.
        let results = self
            .kv
            .declared_results(request, &self.groups)
            .unwrap_or_default();
        let Some(&(_, _, units)) = results.get(at as usize) else {
            return taken;
        };
        let unit_bytes = |region: u8| self.kv.region_unit_bytes(region);
        let bytes = u64::from(units).saturating_mul(unit_bytes(from));

        let receives = reader.layout.receives.get(usize::from(class));
        let receives = receives.map_or(&[][..], Vec::as_slice);
        let mut held: Vec<&str> = writer
            .regions(class)
            .iter()
            .filter_map(|&region| self.region_memory(region))
            .collect();
        held.push(written);
        for memory in self.reading_memories(reader, class) {
            if held.contains(&memory) {
                continue;
            }
            let receive = receives
                .iter()
                .copied()
                .find(|&region| self.region_memory(region) == Some(memory));
            if let Some(receive) = receive {
                let units = bytes.div_ceil(unit_bytes(receive));
                taken.push((
                    usize::from(receive),
                    u32::try_from(units).unwrap_or(u32::MAX),
                ));
            }
        }
        taken
    }

    /// Whether `group` reads the block that `owner` holds at position `at` of `class` in a
    /// memory its writer writes it in, so that its allocation or its pin is passed to the group's
    /// executor (BP §9, obligation 1): a group a crossing brings the block to reads it only by
    /// the crossing's `Replicated` where it reads it in no such memory. True for the owner's own
    /// group, which writes the block, and for a block no crossing brings to the group.
    pub(super) fn reads_where_written(
        &self,
        owner: OwnerId,
        (class, at): (u8, u32),
        group: GroupId,
    ) -> bool {
        let Some(request) = self.request_of(owner) else {
            return true;
        };
        if request
            .attachment(owner)
            .is_some_and(|(home, _)| home == group)
        {
            return true;
        }
        let crossing = request
            .crossings
            .iter()
            .find(|(position, into, ..)| *position == at && *into == group);
        let (Some(&(_, _, from, _)), Some(reader)) = (crossing, self.group(group)) else {
            return true;
        };
        let from = self
            .kv
            .region_index(from)
            .and_then(|index| u8::try_from(index).ok());
        let written = from.and_then(|from| self.region_memory(from));
        written.is_none_or(|written| self.reading_memories(reader, class).contains(&written))
    }
}
