//! The KV of a handoff (`specs/kv-cache.md` §4.1, §4.2, §5.1): what the decode side's tiers hold
//! of a lend's pages, which the KV program's handoff hook decides over ([`Handoff`]), and the
//! import the path it chose calls for. The scheduler's `handoff.rs` owns the roles, the lend and
//! the exchange with the engine; this file owns the pages.
//!
//! A push or a read imports every page of the lend into blocks of the importing request's own
//! (`Import`), whose full pages are committed under their keys once filled, and it runs from the
//! lend's tokens; a pull reads the full pages from the tier as any admission reads a prefix, ends
//! the lend with an import of no page and computes the tokens past its hit, the prompt's partial
//! last page among them. An import that fails leaves the request to an admission of its own,
//! which computes its prompt.
//!
//! A model that keeps a recurrent state (an `overwrite` context, `specs/design.md` §6.2) hands
//! its snapshot off as it does its pages: the push or the read imports the state class's
//! checkpoint at the prompt's last block boundary beside the attention pages, and the request
//! runs from that boundary, computing only the prompt's tokens after it (fewer than a block).
//! Its tiers never hold the snapshot a pull would need, so the hook is shown no page a pull
//! could read and takes a push or a read.

use proto::request::Lend;
use scheduling::kv::{Found, Handoff, Path, Tier, Transport};
use storage::runtime::{self, Completion, Lender, OwnerId};

use super::super::{Blocks, Request, WorkerGroup};
use super::cache::{DEVICE, HOST, REMOTE};
use super::tables::{commit, kv_group, kv_owner, shapes, state_shape};
use super::{Kv, Step};

/// The first cache class of `request`'s model that every request reads: the class whose pages a
/// handoff counts.
fn attention_class(request: &Request, groups: &[WorkerGroup]) -> Option<usize> {
    shapes(request, groups)
        .iter()
        .position(|(kind, _)| kind.required_rows())
}

impl Kv {
    /// The leading full pages of `request`'s prompt that `cache` holds in the remote store: what
    /// a decode replica may pull from there.
    pub(crate) fn stored_pages(&self, request: &Request, groups: &[WorkerGroup]) -> u32 {
        let Some(class) = attention_class(request, groups) else {
            return 0;
        };
        let keys = request.keys.get(class).map_or(&[][..], Vec::as_slice);
        let group = kv_group(request, groups).unwrap_or(runtime::GroupId(0));
        let leading = self
            .expected_hit(keys, group)
            .iter()
            .take_while(|tiers| **tiers & REMOTE != 0)
            .count();
        u32::try_from(leading).unwrap_or(u32::MAX)
    }

    /// The handoff of `request`'s `lend` as this replica's tiers hold its pages by `cache`, the
    /// input of the KV program's handoff hook; `local` when the lend lies in this host's buffer
    /// pool. A model that keeps a recurrent state is shown no page on the host tier or the
    /// store: the snapshot it continues from is imported with the pages, never pulled. `None`
    /// when the request imports nothing and its path is a pull of what the tiers hold: its model
    /// has no class every request reads.
    pub(crate) fn handoff(
        &self,
        request: &Request,
        lend: &Lend,
        local: bool,
        groups: &[WorkerGroup],
    ) -> Option<Handoff> {
        let pulls = state_shape(request, groups).is_none();
        let class = attention_class(request, groups)?;
        let group = kv_group(request, groups)?;
        let block = shapes(request, groups)
            .get(class)
            .map_or(1, |&(_, block)| block.max(1));
        let pages = lend.tokens / block;
        let keys = request.keys.get(class).map_or(&[][..], Vec::as_slice);
        let keys = keys.get(..pages as usize).unwrap_or(keys);
        let tiers = self.expected_hit(keys, group);
        let leading = |bit: u8| {
            if bit != DEVICE && !pulls {
                return 0;
            }
            let held = tiers.iter().take_while(|tiers| **tiers & bit != 0).count();
            u32::try_from(held).unwrap_or(u32::MAX)
        };
        Some(Handoff {
            pages,
            tail: lend.tokens % block,
            found: vec![
                Found {
                    tier: Tier::Device,
                    pages: leading(DEVICE),
                },
                Found {
                    tier: Tier::Host,
                    pages: leading(HOST),
                },
                Found {
                    tier: Tier::Store,
                    pages: if pulls {
                        leading(REMOTE).max(lend.stored.min(pages))
                    } else {
                        0
                    },
                },
            ],
            local,
            // The decode side's Storage Server states the transports both sides have.
            transports: Vec::new(),
        })
    }

    /// The first round of the admission of `request`, which imports a lend from `lender` once
    /// its path is known: for a push or a read, the import of every lent page of each class every
    /// request reads and, for a model that keeps a recurrent state, of the checkpoint at the
    /// prompt's last block boundary; for a pull, the admission's own round and an import of no
    /// page, which ends the lend. A request with no lend, no path or no owner yet asks its
    /// admission's own round.
    pub(crate) fn handoff_requests(
        &self,
        request: &mut Request,
        lender: Option<Lender>,
        step: &Step,
    ) -> Vec<runtime::Request> {
        let (Some(lend), Some(path), Some(owner), Some(lender)) = (
            request.generation().and_then(|input| input.lend.clone()),
            request.path,
            kv_owner(request),
            lender,
        ) else {
            return self.admission_requests(request, step);
        };
        // The Storage Server's span of the handoff names the request.
        let trace = request.input.trace();
        let (push, transport) = match path {
            Path::Push(transport) => (true, transport),
            Path::Read(transport) => (false, transport),
            Path::Pull(_) => {
                // An import of no page copies nothing: it only ends the lend.
                let mut asks = self.admission_requests(request, step);
                asks.push(runtime::Request::Import {
                    owner,
                    tables: Vec::new(),
                    lender,
                    push: false,
                    transport: Transport::Nixl,
                    trace,
                });
                return asks;
            }
        };

        // Every page of the lend, of every class every request reads.
        let shapes = shapes(request, step.groups).to_vec();
        let tables: Vec<(u8, u32, u32)> = shapes
            .iter()
            .enumerate()
            .filter(|(_, (kind, _))| kind.required_rows())
            .filter_map(|(class, &(_, block))| {
                let pages = lend.tokens.div_ceil(block.max(1));
                Some((u8::try_from(class).ok()?, 0, pages))
            })
            .filter(|(.., pages)| *pages > 0)
            .chain(snapshot(lend.tokens, state_shape(request, step.groups)))
            .collect();
        request.blocks = vec![Blocks::default(); shapes.len()];
        request.num_cached_tokens = 0;
        request.num_host_tokens = 0;
        vec![runtime::Request::Import {
            owner,
            tables,
            lender,
            push,
            transport,
            trace,
        }]
    }

    /// Applies the response to `request`'s `Import` of `tables` for `owner` and returns the
    /// requests it calls for. Blocks imported for a lend of `tokens` tokens hold its prompt up to
    /// them: each class's full pages are committed under their keys, read-only from now on, its
    /// partial last page is the request's to write on, and the blocks of its first chunk and the
    /// low watermark follow, so that it runs from the lend's tokens. With a recurrent state's
    /// snapshot imported, the request runs from the snapshot's boundary instead, the last block
    /// boundary of the lend's tokens, and the snapshot is committed as the table's base. A
    /// failed import leaves the request to the admission's own round, which computes what no
    /// tier holds. An import of no page holds nothing.
    pub(super) fn imported(
        &self,
        request: &mut Request,
        (owner, tables): (OwnerId, &[(u8, u32, u32)]),
        completion: &Completion,
        step: &Step,
    ) -> Vec<runtime::Request> {
        if tables.is_empty() {
            return Vec::new();
        }
        let Some(tokens) = request
            .generation()
            .and_then(|input| input.lend.as_ref())
            .map(|lend| lend.tokens)
        else {
            return Vec::new();
        };
        let Completion::Imported { .. } = completion else {
            return self.admission_requests(request, step);
        };

        let shapes = shapes(request, step.groups).to_vec();
        let state = state_shape(request, step.groups);
        // Where the request continues: the snapshot's boundary when one was imported.
        let reached = match snapshot(tokens, state) {
            Some(entry) if tables.contains(&entry) => (entry.1 + 1) * state.map_or(1, |s| s.1),
            _ => tokens,
        };
        let mut follow = Vec::new();
        for &(class, at, pages) in tables {
            let Some(&(kind, block)) = shapes.get(usize::from(class)) else {
                continue;
            };
            let keys = request.keys.get(usize::from(class));
            if kind.is_state() {
                // The snapshot is the table's base, committed under its key as a checkpoint the
                // request computed itself would be.
                let key = keys.and_then(|keys| keys.get(at as usize));
                if let Some(key) = key {
                    let tokens = u16::try_from(block).unwrap_or(u16::MAX);
                    follow.push(commit(owner, class, at, *key, tokens));
                }
                if let Some(table) = request.blocks.get_mut(usize::from(class)) {
                    *table = Blocks {
                        first: at,
                        shared: at + u32::from(key.is_some()),
                        end: at + pages,
                        asked: at + pages,
                    };
                }
                continue;
            }
            let full = reached / block.max(1);
            for at in 0..full {
                let Some(key) = keys.and_then(|keys| keys.get(at as usize)) else {
                    continue;
                };
                let tokens = u16::try_from(block).unwrap_or(u16::MAX);
                follow.push(commit(owner, class, at, *key, tokens));
            }
            if let Some(table) = request.blocks.get_mut(usize::from(class)) {
                *table = Blocks {
                    first: 0,
                    shared: full,
                    end: pages,
                    asked: pages,
                };
            }
        }
        request.num_cached_tokens = reached;

        // The first chunk's blocks, from where the request continues.
        let mut blocks = request.blocks.clone();
        self.first_call_asks(request, (owner, reached), (&mut blocks, &mut follow), step);
        request.blocks = blocks;
        follow
    }
}

/// The state table's entry a handoff of `tokens` lent tokens imports for a model that keeps a
/// recurrent state of `state` (its class, block and interval): the checkpoint at the last block
/// boundary of the tokens, which the prefill kept when its last chunk reached it, as `(class,
/// position, 1)`. `None` without a state, or for fewer tokens than a block, where the decode
/// computes the prompt from its start.
fn snapshot(tokens: u32, state: Option<(usize, u32, u32)>) -> Option<(u8, u32, u32)> {
    let (class, block, _) = state?;
    let position = (tokens / block.max(1)).checked_sub(1)?;
    Some((u8::try_from(class).ok()?, position, 1))
}
