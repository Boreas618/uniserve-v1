//! Manifest assembly: parallel per-rank matching, staging/conversion allocation, copy emission,
//! and transfer round scheduling.

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use super::super::layout::Encoding;
use super::super::rounds;
use super::super::{
    Conversion, ConversionField, Copy, Endpoint, Error, Fill, Gpu, Manifest, Mapping, Missing,
    Planning, Result, Side, Space, Staging,
};
use super::context::{Block, Cell, Context, FieldRef, Form};
use super::placement::Overlaps;
use super::rank::{RankDraft, RankOutput};
use super::runs::{for_each_region_run, merge_copies, merge_fills};
use crate::transfer::LinkEnd;

/// One GPU assignment's manifest under construction.
pub(super) struct Draft<'c, 'r> {
    pub(super) context: &'c Context<'r>,
    /// The source fields of each tensor ordered along its first dimension, as stored and as a
    /// copy reads each (in canonical form when encoded), so a target region visits only the
    /// sources that can meet it: a tensor stacking a layer's experts holds a field per expert
    /// and rank on each side.
    pub(super) stored: Overlaps<'r>,
    pub(super) read: Overlaps<'r>,
    pub(super) gpus: Vec<Gpu>,
    pub(super) mappings: Vec<Mapping>,
    pub(super) stagings: Vec<Staging>,
    pub(super) staging_index: HashMap<(Side, u32, &'r str), u32>,
    pub(super) encodes: BTreeMap<u32, Conversion>,
    pub(super) decodes: BTreeMap<u32, Conversion>,
    pub(super) cells: Vec<Cell>,
    pub(super) fills: Vec<Fill>,
    pub(super) missing: Vec<Missing>,
}

impl<'c, 'r> Draft<'c, 'r> {
    pub(super) fn new(context: &'c Context<'r>, gpus: Vec<Gpu>) -> Self {
        Self {
            context,
            stored: Overlaps::of(context),
            read: Overlaps::by(context, |field| match &field.encoding {
                Encoding::Encoded {
                    canonical: Some(canonical),
                    ..
                } => &canonical.logical,
                _ => &field.logical,
            }),
            gpus,
            mappings: Vec::new(),
            stagings: Vec::new(),
            staging_index: HashMap::new(),
            encodes: BTreeMap::new(),
            decodes: BTreeMap::new(),
            cells: Vec::new(),
            fills: Vec::new(),
            missing: Vec::new(),
        }
    }

    pub(super) fn build(mut self) -> Result<Manifest> {
        let matching = Instant::now();
        let rank_count = self.context.target_rank_count();
        let rank_outputs: Vec<RankOutput<'r>> = if rank_count <= 1 {
            (0..rank_count)
                .map(|rank| {
                    let mut draft =
                        RankDraft::new(self.context, &self.stored, &self.read, self.gpus[rank]);
                    draft.rank(rank as u32)?;
                    Ok(draft.into_output())
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let (context, stored, read, gpus) =
                (self.context, &self.stored, &self.read, &self.gpus);
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..rank_count)
                    .map(|rank| {
                        let gpu = gpus[rank];
                        scope.spawn(move || {
                            let mut draft = RankDraft::new(context, stored, read, gpu);
                            draft.rank(rank as u32)?;
                            Ok::<_, Error>(draft.into_output())
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| {
                        handle
                            .join()
                            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                    })
                    .collect::<Result<Vec<_>>>()
            })?
        };
        for (rank, draft) in rank_outputs.into_iter().enumerate() {
            let rank = rank as u32;
            self.mappings.extend(draft.mappings);
            let base = self.stagings.len() as u32;
            for (local_idx, (group, staging, mut conversion)) in
                draft.stagings.into_iter().enumerate()
            {
                let global = base + local_idx as u32;
                self.stagings.push(staging);
                self.staging_index
                    .insert((Side::Target, rank, group), global);
                conversion.staging = global;
                self.decodes.insert(global, conversion);
            }
            self.cells.extend(draft.cells);
            self.fills.extend(draft.fills);
            self.missing.extend(draft.missing);
        }
        let regions_seconds = matching.elapsed().as_secs_f64();
        let dividing = Instant::now();
        let (links, transfer, bound) = self.choose_sources()?;
        let sources_seconds = dividing.elapsed().as_secs_f64();
        // The copies run as one task, whose fixed cost precedes its bandwidth's time.
        let makespan = if links.is_empty() {
            0.0
        } else {
            self.context.request.task_ns as f64 / 1e9 + transfer
        };
        let cutting = Instant::now();
        let fills = merge_fills(std::mem::take(&mut self.fills));
        let copies = self.copies(&fills)?;
        let copies_seconds = cutting.elapsed().as_secs_f64();
        let scheduling = Instant::now();
        let schedule = self.schedule(copies);
        let rounds_seconds = scheduling.elapsed().as_secs_f64();
        // The copies run in their rounds, one after another, beside the copies that cross no
        // pair of GPUs: the longer of the division's time and the rounds' time, after the
        // task's fixed cost.
        let predicted = if links.is_empty() {
            0.0
        } else {
            self.context.request.task_ns as f64 / 1e9 + transfer.max(schedule.seconds)
        };
        let stagings = std::mem::take(&mut self.stagings);
        Ok(Manifest {
            request: [0; 32],
            gpus: self.gpus,
            mappings: self.mappings,
            stagings,
            encodes: self.encodes.into_values().collect(),
            copies: schedule.copies,
            rounds: crate::transfer::Rounds(schedule.starts),
            decodes: self.decodes.into_values().collect(),
            fills,
            missing: self.missing,
            links,
            makespan,
            bound,
            predicted,
            planning: Planning {
                regions_seconds,
                sources_seconds,
                rounds_seconds,
                copies_seconds,
                ..Planning::default()
            },
            digest: [0; 32],
        })
    }

    /// `copies` in permutation rounds ([`super::rounds`]): a copy between two GPUs is the pair of
    /// the GPU its source bytes lie on and its target rank's GPU, at the least of the pair's
    /// link bandwidth, the source's egress and the target's ingress.
    fn schedule(&self, copies: Vec<Copy>) -> super::super::rounds::Schedule {
        let request = self.context.request;
        let source_end = |endpoint: &Endpoint| -> Option<LinkEnd> {
            let rank = request.source.ranks.get(endpoint.rank as usize)?;
            match endpoint.space {
                Space::Staging { .. } => rank.gpu.map(|gpu| LinkEnd::Device { gpu }),
                Space::Storage { storage } => {
                    let chunks = &rank.storages.get(storage as usize)?.chunks;
                    let index = chunks
                        .partition_point(|chunk| chunk.offset + chunk.length <= endpoint.offset);
                    chunks.get(index)?.binding.end(rank.gpu).ok()
                }
            }
        };
        let mut gpus: Vec<LinkEnd> = Vec::new();
        let mut index = |end: LinkEnd| match gpus.iter().position(|known| *known == end) {
            Some(position) => position,
            None => {
                gpus.push(end);
                gpus.len() - 1
            }
        };
        let paired: Vec<(Copy, Option<(usize, usize)>)> = copies
            .into_iter()
            .map(|copy| {
                let pair = source_end(&copy.source).and_then(|source| {
                    let target = LinkEnd::Device {
                        gpu: *self.gpus.get(copy.target.rank as usize)?,
                    };
                    matches!(source, LinkEnd::Device { .. }).then(|| (index(source), index(target)))
                });
                (copy, pair)
            })
            .collect();
        let rates = &self.context.rates;
        let rate = |source: usize, destination: usize| {
            let (from, into) = (&gpus[source], &gpus[destination]);
            let link = rates
                .links
                .get(&(from.clone(), into.clone()))
                .copied()
                .unwrap_or(0.0);
            let egress = rates.egress.get(from).copied().unwrap_or(f64::INFINITY);
            let ingress = rates.ingress.get(into).copied().unwrap_or(f64::INFINITY);
            link.min(egress).min(ingress)
        };
        rounds::schedule(paired, gpus.len(), rate)
    }

    /// The staging space of `side`'s rank `rank` for `group`, created with
    /// its conversion on first use.
    fn staging(&mut self, side: Side, rank: u32, group: &'r str) -> Result<u32> {
        if let Some(&index) = self.staging_index.get(&(side, rank, group)) {
            return Ok(index);
        }
        let mut bytes = 0;
        let mut fields = Vec::new();
        let mut encoding = None;
        for &at in self.context.group_fields(side, rank, group) {
            let field = self.context.field(side, at);
            if let Encoding::Encoded {
                name, canonical, ..
            } = &field.encoding
            {
                let canonical = canonical.as_ref().ok_or_else(|| {
                    Error::Manifest(format!(
                        "field {} of group {group} has no canonical form",
                        field.tensor
                    ))
                })?;
                bytes = bytes.max(canonical.bytes().end);
                fields.push(ConversionField {
                    storage: at.storage,
                    field: at.field,
                });
                encoding = Some(name.clone());
            }
        }
        let encoding = encoding.ok_or_else(|| {
            Error::Manifest(format!("rank {rank} holds no field of group {group}"))
        })?;
        let index = self.stagings.len() as u32;
        self.stagings.push(Staging {
            side,
            rank,
            group: group.to_owned(),
            bytes,
        });
        self.staging_index.insert((side, rank, group), index);
        let conversion = Conversion {
            staging: index,
            encoding,
            fields,
        };
        match side {
            Side::Source => self.encodes.insert(index, conversion),
            Side::Target => self.decodes.insert(index, conversion),
        };
        Ok(index)
    }

    /// Bind a selected field's numerical view to retained bytes, creating
    /// canonical conversion storage only for selected sources.
    fn space(&mut self, side: Side, at: FieldRef, form: Form) -> Result<Space> {
        let field = self.context.field(side, at);
        match (form, &field.encoding) {
            (Form::Stored, _) => Ok(Space::Storage {
                storage: at.storage,
            }),
            (
                Form::Canonical,
                Encoding::Encoded {
                    group,
                    canonical: Some(_),
                    ..
                },
            ) => {
                let staging = self.staging(side, at.rank, group)?;
                Ok(Space::Staging { staging })
            }
            (Form::Canonical, _) => Err(Error::Manifest(format!(
                "field {} has no canonical form",
                field.tensor
            ))),
        }
    }

    /// The byte copies of every block from its chosen source.
    fn copies(&mut self, fills: &[Fill]) -> Result<Vec<Copy>> {
        let cells = std::mem::take(&mut self.cells);
        // Resolve every block's source/target space sequentially first so staging indices and
        // encode/decode entries are assigned in deterministic cell order, then expand runs in
        // parallel across read-only chunks.
        let mut spaces: Vec<Option<(Space, Space)>> = Vec::with_capacity(cells.len());
        for cell in &cells {
            if let Some((source, source_form)) = cell.chosen
                && matches!(cell.what, Block::Region(_))
            {
                let target_space = self.space(Side::Target, cell.target, cell.form)?;
                let source_space = self.space(Side::Source, source, source_form)?;
                spaces.push(Some((source_space, target_space)));
            } else {
                spaces.push(None);
            }
        }

        let expand =
            |chunk: &[Cell], chunk_spaces: &[Option<(Space, Space)>]| -> Result<Vec<Copy>> {
                let mut out = Vec::with_capacity(chunk.len());
                for (cell, resolved) in chunk.iter().zip(chunk_spaces) {
                    let Some((source, source_form)) = cell.chosen else {
                        continue;
                    };
                    match &cell.what {
                        Block::Bytes(range) => {
                            let target = self.context.field(Side::Target, cell.target);
                            let from = self.context.field(Side::Source, source);
                            out.push(Copy {
                                source: Endpoint {
                                    rank: source.rank,
                                    space: Space::Storage {
                                        storage: source.storage,
                                    },
                                    offset: from.offset + range.start,
                                },
                                target: Endpoint {
                                    rank: cell.target.rank,
                                    space: Space::Storage {
                                        storage: cell.target.storage,
                                    },
                                    offset: target.offset + range.start,
                                },
                                length: range.end - range.start,
                                rows: 1,
                                source_pitch: 0,
                                target_pitch: 0,
                            });
                        }
                        Block::Region(logical) => {
                            let (source_space, target_space) = resolved.ok_or_else(|| {
                                Error::Manifest("region copy missing resolved spaces".into())
                            })?;
                            let into = self.context.view(Side::Target, cell.target, cell.form)?;
                            let from = self.context.view(Side::Source, source, source_form)?;
                            for_each_region_run(
                                logical,
                                &from,
                                &into,
                                |(offsets, length, rows, (source_pitch, target_pitch))| {
                                    out.push(Copy {
                                        source: Endpoint {
                                            rank: source.rank,
                                            space: source_space,
                                            offset: offsets.0,
                                        },
                                        target: Endpoint {
                                            rank: cell.target.rank,
                                            space: target_space,
                                            offset: offsets.1,
                                        },
                                        length,
                                        rows,
                                        source_pitch,
                                        target_pitch,
                                    });
                                    Ok(())
                                },
                            )?;
                        }
                        Block::Pages(pages) => {
                            self.context.page_runs(
                                (cell.target, source),
                                pages.clone(),
                                |((from, into), length, rows, (source_pitch, target_pitch))| {
                                    out.push(Copy {
                                        source: Endpoint {
                                            rank: source.rank,
                                            space: Space::Storage {
                                                storage: source.storage,
                                            },
                                            offset: from,
                                        },
                                        target: Endpoint {
                                            rank: cell.target.rank,
                                            space: Space::Storage {
                                                storage: cell.target.storage,
                                            },
                                            offset: into,
                                        },
                                        length,
                                        rows,
                                        source_pitch,
                                        target_pitch,
                                    });
                                    Ok(())
                                },
                            )?;
                        }
                    }
                }
                Ok(out)
            };

        let workers = super::worker_count(cells.len());
        let copies = if workers <= 1 {
            expand(&cells, &spaces)?
        } else {
            let chunk_size = cells.len().div_ceil(workers);
            let parts = std::thread::scope(|scope| {
                let handles: Vec<_> = cells
                    .chunks(chunk_size)
                    .zip(spaces.chunks(chunk_size))
                    .map(|(chunk, chunk_spaces)| scope.spawn(move || expand(chunk, chunk_spaces)))
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| {
                        handle
                            .join()
                            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            let total: usize = parts.iter().map(Vec::len).sum();
            let mut merged = Vec::with_capacity(total);
            for part in parts {
                merged.extend(part);
            }
            merged
        };
        Ok(merge_copies(copies, fills))
    }
}
