//! The KV of a handoff: what the decode side's tiers hold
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
//! A model that keeps a recurrent state (an `overwrite` context, the architecture documentation) hands
//! its state off as it does its pages: a prefill that transfers keeps the state at the prompt's
//! end in the chunk that ends the prompt (`tables::kept_for`), the push or the read imports that
//! checkpoint beside the attention pages, and the request runs from the lend's tokens, computing
//! none of the prompt again. A state at a block boundary is committed under the block's key as
//! any checkpoint; one inside a block is the request's own, never committed. Another
//! migration's lend holds checkpoints at block boundaries only: its import brings the one at the
//! last boundary of the lend's tokens, and the request computes the tokens after it. Its tiers never hold
//! the state a pull would need, so the hook is shown no page a pull could read and takes a push
//! or a read.

use proto::request::Lend;
use storage::runtime::{self, Completion, Lender, OwnerId};
use uniserve::kv::{Found, Handoff, Medium, Path, Transport};

use super::super::{Blocks, Request, WorkerGroup};
use super::tables::{commit, kv_group, kv_owner, shapes, state_position, state_shape, whole_lend};
use super::{DEVICE, HOST, Kv, REMOTE, Step};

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
                    tier: Medium::Device,
                    pages: leading(DEVICE),
                },
                Found {
                    tier: Medium::Host,
                    pages: leading(HOST),
                },
                Found {
                    tier: Medium::Remote,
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
    /// request reads and, for a model that keeps a recurrent state, of the checkpoint of the
    /// state at the prompt's end; for a pull, the admission's own round and an import of no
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
            kv_owner(request, step.groups),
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
                    transport: storage::runtime::transport_code(Transport::Nixl),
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
            .chain(snapshot(
                lend.tokens,
                whole_lend(request).is_some(),
                state_shape(request, step.groups),
            ))
            .collect();
        request.blocks = vec![Blocks::default(); self.classes.len()];
        (request.live, request.live_asked) = (0, 0);
        request.num_cached_tokens = 0;
        request.num_host_tokens = 0;
        vec![runtime::Request::Import {
            owner,
            tables,
            lender,
            push,
            transport: storage::runtime::transport_code(transport),
            trace,
        }]
    }

    /// Applies the response to `request`'s `Import` of `tables` for `owner` and returns the
    /// requests it calls for. Blocks imported for a lend of `tokens` tokens hold its prompt up to
    /// them: each class's full pages are committed under their keys, read-only from now on, its
    /// partial last page is the request's to write on, and the blocks of its first chunk and the
    /// low watermark follow, so that it runs from the lend's tokens. A recurrent state's
    /// checkpoint imported is the table's base, committed under its key when the lend's tokens
    /// end a block and the request's own otherwise. A failed import leaves the request to the admission's own round, which computes what no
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
        let Some((tokens, whole)) = request
            .generation()
            .and_then(|input| input.lend.as_ref())
            .map(|lend| (lend.tokens, whole_lend(request).is_some()))
        else {
            return Vec::new();
        };
        let Completion::Imported { .. } = completion else {
            return self.admission_requests(request, step);
        };

        let shapes = shapes(request, step.groups).to_vec();
        let state = state_shape(request, step.groups);
        // Where the request continues: the lend's tokens, unless the import brought a state's
        // checkpoint at a block boundary short of them, which it continues from.
        let reached = match snapshot(tokens, whole, state) {
            Some(entry) if !whole && tables.contains(&entry) => {
                (entry.1 + 1) * state.map_or(1, |state| state.1)
            }
            _ => tokens,
        };
        let mut follow = Vec::new();
        for &(class, at, pages) in tables {
            let Some(&(kind, block)) = shapes.get(usize::from(class)) else {
                continue;
            };
            let keys = request.keys.get(usize::from(class));
            if kind.is_overwrite() {
                // The checkpoint is the table's base. At a block boundary it is committed under
                // its key as a checkpoint the request computed itself would be; inside a block it
                // holds the state of the lend's tokens, which no block's key names.
                let key = keys
                    .and_then(|keys| keys.get(at as usize))
                    .filter(|_| reached.is_multiple_of(block.max(1)));
                if let Some(key) = key {
                    let tokens = u16::try_from(block).unwrap_or(u16::MAX);
                    follow.push(commit(owner, class, at, *key, tokens));
                }
                request.unkeyed_state = key.is_none().then_some(at);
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

        // The first chunk's blocks, from where the request continues, plus encoder outputs for
        // any image not yet covered by `reached` (for example, a partial lend rewound to a state
        // checkpoint before an image).
        let mut blocks = request.blocks.clone();
        self.encoder_asks_from(request, reached, &mut blocks, &mut follow, step.groups);
        self.first_call_asks(request, (owner, reached), (&mut blocks, &mut follow), step);
        request.blocks = blocks;
        follow
    }
}

/// The state table's entry a handoff of `tokens` lent tokens imports for a model that keeps a
/// recurrent state of `state` (its class, block and interval), as `(class, position, 1)`: for a
/// `whole` prompt the checkpoint of the state after the tokens, which the prefill kept when its
/// last chunk ended the prompt; otherwise the checkpoint at the last block boundary of the tokens.
/// `None` without a state, without tokens, or short of a block's tokens outside a whole prompt,
/// where the request computes its prompt from its start.
fn snapshot(tokens: u32, whole: bool, state: Option<(usize, u32, u32)>) -> Option<(u8, u32, u32)> {
    let (class, block, _) = state?;
    let position = match whole {
        true if tokens > 0 => state_position(tokens, block),
        true => return None,
        false => (tokens / block.max(1)).checked_sub(1)?,
    };
    Some((u8::try_from(class).ok()?, position, 1))
}
