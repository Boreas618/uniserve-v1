//! Link-aware source selection, encoded-group gather costing, block refinement, and LP/demand
//! apportioning across multi-source cells.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::super::layout::Encoding;
use super::super::pages::Pages;
use super::super::sources::{Demand, Load, Pair};
use super::super::{Binding, Error, LinkLoad, Missing, Reason, Result, Side};
use super::context::{Block, Candidates, Cell, FieldRef, Form, Gather, Traffic};
use super::draft::Draft;
use super::runs::{Run, for_each_region_run, product_spans};
use crate::transfer::LinkEnd;

impl<'c, 'r> Draft<'c, 'r> {
    /// Choose every block's source so that the copies finish earliest, and return the links'
    /// loads and the makespan ([`super::super::sources`]).
    ///
    /// The encoded groups that blocks no affine source holds need are gathered first
    /// ([`Draft::gather`]): a gather moves its whole group, a cost no division shares. Every
    /// block that several sources hold over distinct links is then divided among them: blocks of
    /// one set of links merge into one demand, the solve divides each demand among its links,
    /// and each link's share takes the demand's blocks in order, cutting a block at the row where
    /// the share ends ([`Draft::apportion`]). A block one source holds, or one whose reading
    /// would cross several links even cut to one element, takes its first source.
    pub(super) fn choose_sources(&mut self) -> Result<(Vec<LinkLoad>, f64, f64)> {
        let mut gather_cache: HashMap<(u32, u32, &'r str), Traffic> = HashMap::new();
        let mut cell_traffic = self.reachable(&mut gather_cache)?;
        let gathers = self.gather(&mut cell_traffic);
        self.refine(&mut cell_traffic)?;

        // The bytes no division moves: gathers and blocks read whole.
        let mut fixed: BTreeMap<Pair, Load> = BTreeMap::new();
        for gather in &gathers {
            let traffic = self.gather_traffic_cached(gather, &mut gather_cache)?;
            traffic.add_into(&mut fixed);
        }
        // The link each candidate of a divisible block reads over, by block; `None` for a
        // block read whole from its first source.
        let mut routes: Vec<Option<Vec<Pair>>> = Vec::with_capacity(self.cells.len());
        let mut divisible_traffic: Vec<Option<Vec<Traffic>>> = Vec::with_capacity(self.cells.len());
        let mut chosen_traffic: Vec<Option<Traffic>> = vec![None; self.cells.len()];
        let mut classes: BTreeMap<Vec<Pair>, Vec<usize>> = BTreeMap::new();
        // What the members of each class would move over each of its links, read whole from the
        // source that link reads: the held bytes per byte of the class's share of the link.
        let mut held: BTreeMap<Vec<Pair>, BTreeMap<Pair, Load>> = BTreeMap::new();
        for (index, traffic) in cell_traffic.into_iter().enumerate() {
            let single: Option<Vec<Pair>> = traffic
                .iter()
                .map(|traffic| traffic.single_pair().cloned())
                .collect();
            let mut set = single.clone().unwrap_or_default();
            set.sort();
            set.dedup();
            if set.len() > 1 {
                let per_link = held.entry(set.clone()).or_default();
                for one in &traffic {
                    one.add_into(per_link);
                }
                classes.entry(set).or_default().push(index);
                routes.push(single);
                divisible_traffic.push(Some(traffic));
            } else {
                if let Some(first) = traffic.into_iter().next() {
                    first.into_add(&mut fixed);
                }
                self.cells[index].chosen = self.cells[index].candidates.first().copied();
                routes.push(None);
                divisible_traffic.push(None);
            }
        }

        // The fixed loads, each a demand of one link, then the divisible classes.
        let mut demands: Vec<Demand> = fixed
            .iter()
            .map(|(pair, load)| Demand {
                bytes: load.bytes as f64,
                pairs: vec![pair.clone()],
                held: vec![load.ratio()],
            })
            .collect();
        for (pairs, members) in &classes {
            let per_link = &held[pairs];
            demands.push(Demand {
                bytes: members
                    .iter()
                    .map(|&index| self.cells[index].bytes as f64)
                    .sum(),
                pairs: pairs.clone(),
                held: pairs
                    .iter()
                    .map(|pair| per_link.get(pair).map_or(1.0, Load::ratio))
                    .collect(),
            });
        }
        let (division, bound) = self.context.rates.divide(&demands)?;
        for ((pairs, members), shares) in classes.iter().zip(&division[fixed.len()..]) {
            let quotas: Vec<(Pair, f64)> =
                pairs.iter().cloned().zip(shares.iter().copied()).collect();
            self.apportion(
                members,
                quotas,
                &mut routes,
                &mut divisible_traffic,
                &mut chosen_traffic,
            )?;
        }

        // The loads of the blocks as cut and chosen.
        let mut loads = fixed;
        for (index, route) in routes.iter().enumerate() {
            let cell = &self.cells[index];
            let (Some(_), Some((source, form))) = (route, cell.chosen) else {
                continue;
            };
            if let Some(cached) = chosen_traffic[index].take() {
                cached.into_add(&mut loads);
            } else {
                self.traffic(cell, source, form)?.into_add(&mut loads);
            }
        }
        let makespan = self.context.rates.makespan(&loads)?;
        let links = loads
            .into_iter()
            .map(|(pair, load)| {
                let bandwidth = self.context.rates.link(&pair)?;
                let (source, target) = pair;
                Ok(LinkLoad {
                    seconds: load.held / bandwidth,
                    source,
                    target,
                    bytes: load.bytes,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((links, makespan, bound))
    }

    /// Drop every candidate whose reading of its block, or the gather it needs, crosses a link
    /// the request states no bandwidth for: the Transfer Server cannot copy over it. A block
    /// left with no candidate is [`Missing`] as [`Reason::Unreachable`], its logical box (an
    /// encoded block copied as its bytes, its field's boxes). Returns each kept cell's per-
    /// candidate traffic so later phases reuse it without recomputing runs.
    fn reachable(
        &mut self,
        gather_cache: &mut HashMap<(u32, u32, &'r str), Traffic>,
    ) -> Result<Vec<Vec<Traffic>>> {
        let links = &self.context.rates.links;
        let cells = std::mem::take(&mut self.cells);
        let mut kept = Vec::with_capacity(cells.len());
        let mut kept_traffic = Vec::with_capacity(cells.len());
        let mut unreached = Vec::new();
        let workers = super::worker_count(cells.len());
        if workers <= 1 {
            for mut cell in cells {
                let mut candidates = Candidates::with_capacity(cell.candidates.len());
                let mut traffics = Vec::with_capacity(cell.candidates.len());
                for &(source, form) in &cell.candidates {
                    let gather_ok = match self.gathering(&cell, source, form) {
                        Some(gather) => self
                            .gather_traffic_cached(&gather, gather_cache)?
                            .all_stated(links),
                        None => true,
                    };
                    let traffic = self.traffic(&cell, source, form)?;
                    if traffic.all_stated(links) && gather_ok {
                        candidates.push((source, form));
                        traffics.push(traffic);
                    }
                }
                if candidates.is_empty() {
                    unreached.push(cell);
                } else {
                    cell.candidates = candidates;
                    kept.push(cell);
                    kept_traffic.push(traffics);
                }
            }
        } else {
            // Partition cells into contiguous chunks and evaluate per-candidate reachability and
            // traffic read-only in parallel, then merge in exact chunk order for determinism.
            let chunk_size = cells.len().div_ceil(workers);
            let mut chunks: Vec<Vec<Cell>> = Vec::with_capacity(workers);
            let mut iter = cells.into_iter();
            while chunks.len() < workers {
                let piece: Vec<Cell> = iter.by_ref().take(chunk_size).collect();
                if piece.is_empty() {
                    break;
                }
                chunks.push(piece);
            }
            let this: &Self = self;
            let results = std::thread::scope(|scope| {
                let handles: Vec<_> = chunks
                    .into_iter()
                    .map(|chunk| {
                        scope.spawn(move || {
                            let mut local_cache: HashMap<(u32, u32, &'r str), Traffic> =
                                HashMap::new();
                            let mut local_kept = Vec::with_capacity(chunk.len());
                            let mut local_traffic = Vec::with_capacity(chunk.len());
                            let mut local_unreached = Vec::new();
                            for mut cell in chunk {
                                let mut candidates =
                                    Candidates::with_capacity(cell.candidates.len());
                                let mut traffics = Vec::with_capacity(cell.candidates.len());
                                for &(source, form) in &cell.candidates {
                                    let gather_ok = match this.gathering(&cell, source, form) {
                                        Some(gather) => this
                                            .gather_traffic_cached(&gather, &mut local_cache)?
                                            .all_stated(links),
                                        None => true,
                                    };
                                    let traffic = this.traffic(&cell, source, form)?;
                                    if traffic.all_stated(links) && gather_ok {
                                        candidates.push((source, form));
                                        traffics.push(traffic);
                                    }
                                }
                                if candidates.is_empty() {
                                    local_unreached.push(cell);
                                } else {
                                    cell.candidates = candidates;
                                    local_kept.push(cell);
                                    local_traffic.push(traffics);
                                }
                            }
                            Ok::<_, Error>((
                                local_kept,
                                local_traffic,
                                local_unreached,
                                local_cache,
                            ))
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
            })?;
            for (local_kept, local_traffic, local_unreached, local_cache) in results {
                kept.extend(local_kept);
                kept_traffic.extend(local_traffic);
                unreached.extend(local_unreached);
                for (key, value) in local_cache {
                    gather_cache.entry(key).or_insert(value);
                }
            }
        }
        for cell in unreached {
            let field = self.context.field(Side::Target, cell.target);
            let boxes = match &cell.what {
                Block::Region(logical) => vec![logical.clone()],
                Block::Bytes(_) => product_spans(&field.logical),
                Block::Pages(pages) => {
                    let paged = Pages::stored(field)?.ok_or_else(|| {
                        Error::Manifest(format!(
                            "field {} is not stored in E4M3 pages",
                            field.tensor
                        ))
                    })?;
                    pages.clone().flat_map(|page| paged.boxes(page)).collect()
                }
            };
            for logical in boxes {
                self.missing.push(Missing {
                    rank: cell.target.rank,
                    storage: cell.target.storage,
                    tensor: field.tensor.clone(),
                    logical,
                    reason: Reason::Unreachable,
                });
            }
        }
        self.cells = kept;
        Ok(kept_traffic)
    }

    /// Give the blocks `members` of one class (indices of cells) to its links by `quotas`, each
    /// link's bytes: the blocks fill one link's quota after another, smallest quota first, a
    /// block cut at the row nearest where a quota ends, so each cut moves less than a row from
    /// the solve's division. A link whose quota holds less than one row of the class's blocks
    /// takes none: copying that row would open a link the division barely uses, and its bytes
    /// go to the links that carry the division. The last, largest, link takes what rounding
    /// leaves, so rounding never opens a link. `routes` states each block's candidates' links,
    /// and grows by the pieces cut off.
    fn apportion(
        &mut self,
        members: &[usize],
        quotas: Vec<(Pair, f64)>,
        routes: &mut Vec<Option<Vec<Pair>>>,
        divisible_traffic: &mut Vec<Option<Vec<Traffic>>>,
        chosen_traffic: &mut Vec<Option<Traffic>>,
    ) -> Result<()> {
        let row = members
            .iter()
            .map(|&member| self.rows(&self.cells[member]).1)
            .min()
            .unwrap_or(1) as f64;
        let mut quotas: Vec<(Pair, f64)> = quotas
            .into_iter()
            .filter(|(_, bytes)| *bytes > 0.0)
            .collect();
        quotas.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let Some(largest) = quotas.last().cloned() else {
            return Err(Error::Manifest(
                "the solve gave a class's blocks no link".into(),
            ));
        };
        quotas.retain(|(_, bytes)| *bytes >= row);
        if quotas.is_empty() {
            quotas.push(largest);
        }
        let mut current = 0;
        for &member in members {
            let mut index = member;
            loop {
                let last = current + 1 == quotas.len();
                let (count, row) = self.rows(&self.cells[index]);
                // The rows of this block the current link's quota still holds.
                let rows = if last {
                    count
                } else {
                    ((quotas[current].1 / row as f64).round().max(0.0) as u64).min(count)
                };
                if rows == 0 {
                    current += 1;
                    continue;
                }
                let route = routes[index].clone();
                let pair = &quotas[current].0;
                let position = route
                    .as_ref()
                    .and_then(|pairs| pairs.iter().position(|route| route == pair))
                    .ok_or_else(|| Error::Manifest("a block's share has no source".into()))?;
                let candidate = self.cells[index].candidates[position];
                if rows == count {
                    self.cells[index].chosen = Some(candidate);
                    chosen_traffic[index] = divisible_traffic[index]
                        .take()
                        .map(|mut traffics| traffics.swap_remove(position));
                    quotas[current].1 -= self.cells[index].bytes as f64;
                    break;
                }
                let (mut head, tail) = self.cut(&self.cells[index], rows);
                head.chosen = Some(candidate);
                quotas[current].1 -= head.bytes as f64;
                self.cells[index] = head;
                divisible_traffic[index] = None;
                chosen_traffic[index] = None;
                self.cells.push(tail);
                routes.push(route);
                divisible_traffic.push(None);
                chosen_traffic.push(None);
                index = self.cells.len() - 1;
                current += 1;
            }
        }
        Ok(())
    }

    /// The rows a block is cut at: the count and bytes of the indices of its outermost
    /// dimension that holds more than one, of the elements of an encoded field's bytes, or of
    /// an E4M3 page field's pages (their mean bytes). A block of one element is one row.
    fn rows(&self, cell: &Cell) -> (u64, u64) {
        match &cell.what {
            Block::Region(logical) => logical
                .iter()
                .find(|span| span.count > 1)
                .map_or((1, cell.bytes), |span| {
                    (span.count, cell.bytes / span.count)
                }),
            Block::Bytes(range) => {
                let element = self.context.field(Side::Target, cell.target).element;
                let length = range.end - range.start;
                if element > 0 && length.is_multiple_of(element) {
                    (length / element, element)
                } else {
                    (length, 1)
                }
            }
            // A page's values and scale come from one source page: a block is cut between
            // pages only.
            Block::Pages(pages) => {
                let count = pages.end - pages.start;
                (count, cell.bytes / count.max(1))
            }
        }
    }

    /// `cell` cut after its first `rows` rows ([`Draft::rows`]): the block of those rows and
    /// the block of the rest, with the same sources.
    fn cut(&self, cell: &Cell, rows: u64) -> (Cell, Cell) {
        let (count, row) = self.rows(cell);
        let (mut head, mut tail) = (cell.clone(), cell.clone());
        match &cell.what {
            Block::Region(logical) => {
                if let Some(dim) = logical.iter().position(|span| span.count > 1) {
                    let mut first = logical.clone();
                    let mut rest = logical.clone();
                    first[dim] = logical[dim].narrow(0, rows);
                    rest[dim] = logical[dim].narrow(rows, count - rows);
                    head.what = Block::Region(first);
                    tail.what = Block::Region(rest);
                }
            }
            Block::Bytes(range) => {
                let middle = range.start + rows * row;
                head.what = Block::Bytes(range.start..middle);
                tail.what = Block::Bytes(middle..range.end);
            }
            Block::Pages(pages) => {
                let middle = pages.start + rows;
                head.what = Block::Pages(pages.start..middle);
                tail.what = Block::Pages(middle..pages.end);
            }
        }
        head.bytes = rows * row;
        tail.bytes = cell.bytes - head.bytes;
        (head, tail)
    }

    /// Cut every block that several sources hold until reading it from each of them crosses
    /// one link: a source or target storage whose chunks lie at several places (some on a GPU,
    /// some in host storage) reads a block over as many links, which no one share of the solve
    /// states. Halving at rows finds the places' bounds; a block of one element stays whole.
    fn refine(&mut self, cell_traffic: &mut Vec<Vec<Traffic>>) -> Result<()> {
        let cells = std::mem::take(&mut self.cells);
        let traffics = std::mem::take(cell_traffic);
        self.cells.reserve(cells.len());
        cell_traffic.reserve(traffics.len());
        for (cell, traffic) in cells.into_iter().zip(traffics) {
            self.refine_cell(cell, Some(traffic), cell_traffic)?;
        }
        Ok(())
    }

    fn refine_cell(
        &mut self,
        cell: Cell,
        cached: Option<Vec<Traffic>>,
        out_traffic: &mut Vec<Vec<Traffic>>,
    ) -> Result<()> {
        let traffic = match cached {
            Some(traffic) => traffic,
            None => cell
                .candidates
                .iter()
                .map(|&(source, form)| self.traffic(&cell, source, form))
                .collect::<Result<Vec<_>>>()?,
        };
        if cell.candidates.len() > 1 {
            let crossing = traffic.iter().any(|t| t.len() > 1);
            let (count, _) = self.rows(&cell);
            if crossing && count > 1 {
                let (head, tail) = self.cut(&cell, count / 2);
                self.refine_cell(head, None, out_traffic)?;
                return self.refine_cell(tail, None, out_traffic);
            }
        }
        self.cells.push(cell);
        out_traffic.push(traffic);
        Ok(())
    }

    /// Choose the encoded source groups to gather to their receivers, and drop every candidate
    /// that reads a group not chosen. A block no affine source holds needs one of its sources'
    /// groups gathered: such blocks are taken largest first, and one whose groups are none of
    /// those chosen chooses the group that serves the most bytes of such blocks. A gather moves
    /// its whole group, a fixed cost, so a block an affine source holds never causes one; a
    /// group gathered is a source of every block it holds.
    fn gather(&mut self, cell_traffic: &mut [Vec<Traffic>]) -> BTreeSet<Gather<'r>> {
        let groups = |cell: &Cell| -> Vec<Gather<'r>> {
            let mut groups: Vec<Gather<'r>> = cell
                .candidates
                .iter()
                .filter_map(|&(source, form)| self.gathering(cell, source, form))
                .collect();
            groups.dedup();
            groups
        };
        let mut forced: Vec<usize> = (0..self.cells.len())
            .filter(|&index| {
                let cell = &self.cells[index];
                !cell.candidates.is_empty()
                    && cell
                        .candidates
                        .iter()
                        .all(|&(source, form)| self.gathering(cell, source, form).is_some())
            })
            .collect();
        forced.sort_by_key(|&index| std::cmp::Reverse(self.cells[index].bytes));
        let mut serves: BTreeMap<Gather<'r>, u64> = BTreeMap::new();
        for &index in &forced {
            for group in groups(&self.cells[index]) {
                *serves.entry(group).or_default() += self.cells[index].bytes;
            }
        }
        let mut chosen = BTreeSet::new();
        for &index in &forced {
            let candidates = groups(&self.cells[index]);
            if candidates.iter().any(|group| chosen.contains(group)) {
                continue;
            }
            // The first of those serving the most.
            let best = candidates
                .into_iter()
                .rev()
                .max_by_key(|group| serves.get(group).copied().unwrap_or(0));
            if let Some(best) = best {
                chosen.insert(best);
            }
        }
        for (index, traffic_slot) in cell_traffic.iter_mut().enumerate().take(self.cells.len()) {
            let cell = &self.cells[index];
            let mut kept = Candidates::with_capacity(cell.candidates.len());
            let mut kept_traffic = Vec::with_capacity(traffic_slot.len());
            for (&(source, form), traffic) in
                cell.candidates.iter().zip(std::mem::take(traffic_slot))
            {
                if self
                    .gathering(cell, source, form)
                    .is_none_or(|group| chosen.contains(&group))
                {
                    kept.push((source, form));
                    kept_traffic.push(traffic);
                }
            }
            self.cells[index].candidates = kept;
            *traffic_slot = kept_traffic;
        }
        chosen
    }

    /// Cached [`Self::gather_traffic`] keyed by `(receiver_rank, source_rank, source_group)`.
    fn gather_traffic_cached<'a>(
        &self,
        gather: &Gather<'r>,
        cache: &'a mut HashMap<(u32, u32, &'r str), Traffic>,
    ) -> Result<&'a Traffic> {
        let key = (gather.0, gather.2, gather.3);
        if let std::collections::hash_map::Entry::Vacant(entry) = cache.entry(key) {
            let traffic = self.gather_traffic(gather)?;
            entry.insert(traffic);
        }
        Ok(&cache[&key])
    }

    /// The bytes gathering `gather` moves: every field of the source group on the source rank,
    /// from where its chunks lie to the receiver's GPU.
    ///
    /// The group's fields come from the context's index of encoded groups
    /// ([`Context::group_fields`]), so a gather costs its group's size: every block of every
    /// candidate asks for one while sources are chosen, and an epoch of stacked experts holds
    /// hundreds of thousands of fields on each rank.
    fn gather_traffic(&self, gather: &Gather<'r>) -> Result<Traffic> {
        let (receiver_rank, _, source_rank, group) = *gather;
        let receiver = Binding::Rank.end(Some(self.gpus[receiver_rank as usize]))?;
        let rank = self.context.rank(Side::Source, source_rank);
        let mut traffic = Traffic::Empty;
        for &at in self.context.group_fields(Side::Source, source_rank, group) {
            let storage = &rank.storages[at.storage as usize];
            let extent = storage.layout.fields[at.field as usize].bytes();
            for chunk in &storage.chunks {
                let start = extent.start.max(chunk.offset);
                let end = extent.end.min(chunk.offset + chunk.length);
                if end > start {
                    // A field's bytes in one chunk move as one contiguous copy.
                    let pair = (chunk.binding.end(rank.gpu)?, receiver.clone());
                    let load = Load::of(&self.context.rates, &pair, end - start, 1);
                    traffic.add(pair, load);
                }
            }
        }
        Ok(traffic)
    }

    /// The bytes reading `cell` from `source` in `form` moves over each link, and the held bytes
    /// of its copies there ([`Load`]): each retained chunk's actual storage link. A logical field may span device pages, offloaded host
    /// pages, and remote pages; its rank's execution GPU does not determine where those bytes
    /// reside. A source read in canonical form is read on the receiver, where its group was
    /// gathered ([`Draft::gather_traffic`]).
    fn traffic(&self, cell: &Cell, source: FieldRef, form: Form) -> Result<Traffic> {
        let mut traffic = Traffic::Empty;
        let receiver = Binding::Rank.end(Some(self.gpus[cell.target.rank as usize]))?;
        let mut accumulate =
            |((from, into), length, rows, (source_pitch, target_pitch)): Run| -> Result<()> {
                let mut row = 0;
                let mut done = 0;
                while row < rows {
                    // Encoded fields are gathered and converted on the receiver.
                    // Their subsequent canonical copies use its local link.
                    let (source_storage, source_left) = if form == Form::Canonical {
                        (receiver.clone(), u64::MAX)
                    } else {
                        self.storage_at(
                            Side::Source,
                            source,
                            form,
                            from + row * source_pitch + done,
                        )?
                    };
                    let (target_storage, target_left) = self.storage_at(
                        Side::Target,
                        cell.target,
                        cell.form,
                        into + row * target_pitch + done,
                    )?;
                    let (bytes, count) =
                        if done == 0 && length <= source_left && length <= target_left {
                            let fitting = |left: u64, pitch: u64| match pitch {
                                0 => rows - row,
                                pitch => ((left - length) / pitch + 1).min(rows - row),
                            };
                            (
                                length,
                                fitting(source_left, source_pitch)
                                    .min(fitting(target_left, target_pitch)),
                            )
                        } else {
                            ((length - done).min(source_left).min(target_left), 1)
                        };
                    // Rows at a pitch run as one pitched copy, rows whose pitches are their width
                    // as one contiguous copy.
                    let pitched = count > 1 && (source_pitch != bytes || target_pitch != bytes);
                    let pair = (source_storage, target_storage);
                    let load = if pitched {
                        Load::of(&self.context.rates, &pair, bytes, count)
                    } else {
                        Load::of(&self.context.rates, &pair, bytes * count, 1)
                    };
                    traffic.add(pair, load);
                    if done == 0 && bytes == length {
                        row += count;
                    } else {
                        done += bytes;
                        if done == length {
                            done = 0;
                            row += 1;
                        }
                    }
                }
                Ok(())
            };
        match &cell.what {
            Block::Bytes(range) => {
                accumulate((
                    (
                        self.context.field(Side::Source, source).offset + range.start,
                        self.context.field(Side::Target, cell.target).offset + range.start,
                    ),
                    range.end - range.start,
                    1,
                    (0, 0),
                ))?;
            }
            Block::Region(logical) => {
                let from_view = self.context.view(Side::Source, source, form)?;
                let into_view = self.context.view(Side::Target, cell.target, cell.form)?;
                for_each_region_run(logical, &from_view, &into_view, accumulate)?;
            }
            Block::Pages(pages) => {
                self.context
                    .page_runs((cell.target, source), pages.clone(), accumulate)?;
            }
        }
        Ok(traffic)
    }

    fn gathering(&self, cell: &Cell, source: FieldRef, form: Form) -> Option<Gather<'r>> {
        if form != Form::Canonical {
            return None;
        }
        let Encoding::Encoded { group, .. } = &self.context.field(Side::Source, source).encoding
        else {
            return None;
        };
        let target = match (
            &cell.form,
            &self.context.field(Side::Target, cell.target).encoding,
        ) {
            (Form::Canonical, Encoding::Encoded { group, .. }) => Some(group.as_str()),
            _ => None,
        };
        Some((cell.target.rank, target, source.rank, group.as_str()))
    }

    fn storage_at(
        &self,
        side: Side,
        field: FieldRef,
        form: Form,
        offset: u64,
    ) -> Result<(LinkEnd, u64)> {
        let target_gpu = (side == Side::Target).then(|| self.gpus[field.rank as usize]);
        self.context
            .storage_at(side, field, form, target_gpu, offset)
    }
}
