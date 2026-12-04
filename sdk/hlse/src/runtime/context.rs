//! Contexts: what one request keeps on the device between steps.
//!
//! A context is tensors a model's functions wrote for a request at earlier steps and read at
//! later ones: an attention layer's keys and values, a recurrent layer's state, a diffusion
//! latent, an encoder's output. It is a function of the request's record, so the base may drop
//! it and have the model compute it again.
//!
//! A model declares each context by two choices, and the base does every memory
//! operation from them: it looks up what other requests already computed, grows the
//! context by what the schedule grants, publishes what is final, and reclaims what is dropped.
//!
//! | Question | Choice | What the base does with it |
//! | --- | --- | --- |
//! | Does a written position change later? | No: [`Context::append`] | A full page is published and other requests map it |
//! | | Yes: [`Context::overwrite`] | The context is private; a copy is published at page boundaries |
//! | What does a position depend on? | Every input up to it: the default | The key is the digest of the input prefix |
//! | | Every input up to some after it: [`Context::after`] | The key of a block also covers the inputs after it its last position reads, and a block is published once the record holds them |
//! | | The input of the call that wrote it: [`Context::content`] | The key is the digest of that input |
//!
//! ## A context keyed by content
//!
//! An encoder's output is a context of [`Context::content`]: an image's encoding is a function of
//! the image alone, which the base keys by the image's digest and shares between requests. One
//! call writes it and the request's steps read it, and each is lent the halves of what it does:
//!
//! | Call | `past` | `present` |
//! | --- | --- | --- |
//! | The call that writes it (`encode`) | Its input: an image's patch rows, `[patches, width]` | Its rows: `[rows, bytes / element]` in the element type the model computes them in |
//! | A step that reads it | The rows it holds at the step's tokens, `[tokens, width]`; any row at a token it does not hold | One U8 flag a token, `[tokens, 1]`: set where the context holds the token's position |
//!
//! A step whose tokens can hold no row of it (a decode) is lent neither half: both are unbound.
//!
//! ## A call of a media request
//!
//! A media request's calls are its positions (`Request::media`): each batch of a call computes
//! one request, whose record and call index it reads through its request. Such a call is lent
//! the request's storage whole:
//!
//! | Context | `past` | `present` |
//! | --- | --- | --- |
//! | Overwritten, of one field | unbound | the request's live state: the field's declared extents, which a model of extents varying by request (a video's latents) views at the request's own within them |
//! | Keyed by content | the request's rows, read-only | the same rows: the buffer of the context's name the model's workspace states (`Model::workspace`) |
//!
//! What its calls compute in beyond its contexts are the request's other buffers, lent by name
//! (`Batch::workspace`).
//!
//! ## Positions past a step's commit
//!
//! Two more facts of an appended context concern the positions around the ones a step commits,
//! and the base reserves and keys the context from them:
//!
//! | Fact | Declared by | What the base does with it |
//! | --- | --- | --- |
//! | A step writes positions past the last one it commits (a drafter's chain) | [`Context::ahead`] | It reserves them with the step and publishes none of them |
//! | A position depends on the input after it (an entry that embeds the next token) | [`Context::after`] | Its block keys cover that many more tokens, and a block is published once the record holds them |
//!
//! ## The draft cache and a model's own encoding
//!
//! Two more facts of an appended context concern how the base lays it out whatever the
//! deployment's options:
//!
//! | Fact | Declared by | What the base does with it |
//! | --- | --- | --- |
//! | Only the model's drafter writes it (the draft cache) | [`Context::draft`] | It keeps the context in pages whether or not the deployment speculates, so every count of drafts (`num_draft_tokens`) lays out one layout |
//! | Its fields hold the model's own encoding in the element types it declares | [`Context::encoded`] | It stores them in those types, and refuses a deployment that states another cache element type (`kv_cache_config.dtype`) |
//!
//! ## A field split over the tensor-parallel group
//!
//! Each rank of a tensor-parallel group keeps its own part of a context: an attention layer's
//! keys and values of the heads it holds, a recurrent layer's state of its heads and channels.
//! Which ranges of the model's axes a rank's entry holds is a fact of the model alone, which a
//! model states per field by [`Context::shard`] (DTensor's `Shard(dim)`): one dimension of the
//! field's entry concatenates [`Slice`]s of the model's global axes. From it the base moves a
//! request's pages between replicas of other tensor-parallel layouts (a handoff from a prefill
//! replica, a migration to a target of another layout), each range of each axis from a rank that
//! holds it. A field the model states no shard of moves only between replicas of one layout.

use serde::{Deserialize, Serialize};

use crate::mesh::Split;
use crate::tensor::{DType, Tensor};
use crate::{Result, base};

/// One context of a request, as a model declares it in
/// [`Model::contexts`](crate::model::Model::contexts) and as the base lends it in a batch. The
/// declaration crosses to the base; the two halves are the base's, lent for one call.
#[derive(Debug, Serialize, Deserialize)]
pub struct Context {
    bytes: usize,
    appends: bool,
    window: Option<usize>,
    content: bool,
    /// The layers the context keeps, each the same fields.
    layers: usize,
    /// What each layer keeps, in layout order: a field's name, its element type, and the extents
    /// of one entry of it, a position's for an appended context and a request's state for an
    /// overwritten one. The base lays the context out from them alone.
    fields: Vec<(String, DType, Vec<usize>)>,
    /// The positions one entry of each field stands for, in the fields' order: one for a field
    /// kept at every position ([`Context::every`]).
    strides: Vec<usize>,
    /// The positions past the last one a step commits that the step writes ([`Context::ahead`]).
    #[serde(default)]
    ahead: usize,
    /// The input positions past its own that a position depends on ([`Context::after`]).
    #[serde(default)]
    after: usize,
    /// Whether the context is the model's draft cache ([`Context::draft`]).
    #[serde(default)]
    draft: bool,
    /// Whether the context's fields hold the model's own encoding ([`Context::encoded`]).
    #[serde(default)]
    encoded: bool,
    /// How each field is split over the tensor-parallel group, in the fields' order
    /// ([`Context::shard`]); `None` for a field the model states no split of.
    #[serde(default)]
    shards: Vec<Option<Shard>>,
    /// What earlier steps wrote: read-only in a forward.
    #[serde(skip, default = "Tensor::unbound")]
    past: Tensor,
    /// What this step writes.
    #[serde(skip, default = "Tensor::unbound")]
    present: Tensor,
}

impl Context {
    /// A context that every step appends to and no later step changes: `layers` layers, each
    /// keeping `fields` at every position, given as a field's name, its element type and the
    /// extents of one position's entry of it (an attention layer's keys and values `[kv_heads,
    /// head_dim]` each, a row of hidden states `[width]`). A kernel reads and writes a field by
    /// its name ([`pages`]).
    pub fn append(layers: usize, fields: &[(&str, DType, &[usize])]) -> Self {
        let mut context = Self::new(0, true);
        context.layers = layers;
        context.fields = fields
            .iter()
            .map(|(name, dtype, dims)| ((*name).to_owned(), *dtype, dims.to_vec()))
            .collect();
        context.strides = vec![1; fields.len()];
        context.shards = vec![None; fields.len()];
        context.bytes = context.position_bytes();
        context
    }

    /// States that the appended context keeps one entry of field `name` for every `positions`
    /// consecutive positions of a page, such as an indexer's key of each group of positions,
    /// rather than one at each position. A field the context does not declare, or zero
    /// positions, leaves the declaration as it is.
    pub fn every(mut self, name: &str, positions: usize) -> Self {
        if let Some(index) = self.fields.iter().position(|(field, ..)| field == name)
            && positions > 0
        {
            self.strides[index] = positions;
            self.bytes = self.position_bytes();
        }
        self
    }

    /// The bytes of one position of an appended context over every layer: each field's entry
    /// shared among the positions it stands for.
    fn position_bytes(&self) -> usize {
        let layer: usize = self
            .fields
            .iter()
            .zip(&self.strides)
            .map(|((_, dtype, dims), stride)| {
                dims.iter().product::<usize>() * dtype.size() / stride
            })
            .sum();
        self.layers * layer
    }

    /// A context that every step overwrites in place: `layers` layers, each keeping `fields` of
    /// one request, given as a field's name, its element type and the extents of one request's
    /// state of it (a convolution's window `[history, channels]`, a delta rule's matrices
    /// `[heads, key_dim, value_dim]`). A kernel reads and writes a field by its name
    /// ([`field`]).
    pub fn overwrite(layers: usize, fields: &[(&str, DType, &[usize])]) -> Self {
        let fields: Vec<(String, DType, Vec<usize>)> = fields
            .iter()
            .map(|(name, dtype, dims)| ((*name).to_owned(), *dtype, dims.to_vec()))
            .collect();
        let layer: usize = fields
            .iter()
            .map(|(_, dtype, dims)| dims.iter().product::<usize>() * dtype.size())
            .sum();

        Self {
            layers,
            strides: vec![1; fields.len()],
            shards: vec![None; fields.len()],
            fields,
            ..Self::new(layers * layer, false)
        }
    }

    /// States how field `name` is split over the tensor-parallel group: dimension `dim` of its
    /// entry concatenates `slices`, in order, each a range of one of the model's global axes
    /// (an attention layer's `[kv_heads, head_dim]` entry holds the rank's slice of the layer's
    /// key/value heads along dimension 0; a convolution window `[history, channels]` holds the
    /// rank's slices of the query, key and value channels along dimension 1). The slice at
    /// position `i` of the list is the `i`-th axis of the field: two ranks' slices at one
    /// position and of one extent are ranges of the same axis. Every other dimension of the
    /// entry is the whole of its axis on every rank. The base moves the field between replicas
    /// of other tensor-parallel layouts by these ranges, from any rank that holds each of them.
    ///
    /// # Panics
    ///
    /// A field the context does not declare, a `dim` past its entry's dimensions, no slice, a
    /// slice that reaches past its axis, or slices whose counts do not sum to the extent of
    /// dimension `dim`.
    #[must_use]
    pub fn shard(mut self, name: &str, dim: usize, slices: &[Slice]) -> Self {
        let index = self
            .fields
            .iter()
            .position(|(field, ..)| field == name)
            .unwrap_or_else(|| panic!("the context declares no field `{name}` to shard"));
        let dims = &self.fields[index].2;
        assert!(
            dim < dims.len(),
            "field `{name}` has {} dimensions, and its shard names dimension {dim}",
            dims.len()
        );
        assert!(
            !slices.is_empty(),
            "a shard of field `{name}` holds at least one slice"
        );
        for slice in slices {
            assert!(
                slice.start + slice.count <= slice.extent,
                "a slice of field `{name}` holds {} .. {} of an axis of {}",
                slice.start,
                slice.start + slice.count,
                slice.extent
            );
        }
        let held: usize = slices.iter().map(|slice| slice.count).sum();
        assert!(
            held == dims[dim],
            "the slices of field `{name}` hold {held} entries of dimension {dim}, whose extent is \
             {}",
            dims[dim]
        );

        self.shards[index] = Some(Shard {
            dim,
            slices: slices.to_vec(),
        });
        self
    }

    /// Keeps the last `positions` positions only: the context window of a layer that attends
    /// no further back.
    pub fn window(mut self, positions: usize) -> Self {
        self.window = Some(positions);
        self
    }

    /// States that a position depends only on the input of the call that wrote it, so requests
    /// with the same input share it whatever preceded it.
    ///
    /// # Panics
    ///
    /// Refused for a context whose positions depend on the input after them ([`Self::after`]),
    /// which no single call's input determines.
    pub fn content(mut self) -> Self {
        assert!(
            self.after == 0,
            "a context keyed by content depends on no input after its positions, and this one \
             declares {} positions after",
            self.after
        );
        assert!(
            !self.draft,
            "a context keyed by content is no draft cache, which a request's prefix keys"
        );
        self.content = true;
        self
    }

    /// States that a step writes this appended context at up to `positions` positions past the
    /// last position it commits: a drafter's chain, whose entries at the drafts it proposes the
    /// next step reads. The base reserves them with the step, publishes none of them, and treats
    /// them as unwritten until a later step computes them. Zero positions, the default, writes
    /// none.
    ///
    /// # Panics
    ///
    /// Refused for an overwritten context, which keeps a request's state rather than positions.
    #[must_use]
    pub fn ahead(mut self, positions: usize) -> Self {
        assert!(
            self.appends || positions == 0,
            "an overwritten context keeps no positions, so a step writes none of it {positions} \
             positions ahead"
        );
        self.ahead = positions;
        self
    }

    /// States that position `p` of this appended context depends on the input through
    /// `p + positions`: an entry that embeds the token after its position (a multi-token
    /// prediction head's). Its block keys cover `positions` more tokens, and the base publishes a
    /// block only once the request's record holds them. Zero positions, the default, depends on
    /// the input up to the position alone.
    ///
    /// # Panics
    ///
    /// Refused for an overwritten context, whose published copies are keyed by the prefix they
    /// follow, and for a context keyed by content ([`Self::content`]), keyed by its call's input
    /// alone.
    #[must_use]
    pub fn after(mut self, positions: usize) -> Self {
        assert!(
            positions == 0 || (self.appends && !self.content),
            "only an appended context keyed by prefix depends on input after its positions, and \
             this one is {}",
            if self.appends {
                "keyed by content"
            } else {
                "overwritten"
            }
        );
        self.after = positions;
        self
    }

    /// States that this appended context is the model's draft cache: the entries its drafter
    /// writes, which only a forward that drafts writes (Qwen3.6's MTP layer's keys and values,
    /// DeepSeek-V4.1's DSpark context). A model whose checkpoint carries a drafter declares it
    /// whether or not the deployment speculates, and the base keeps it in pages either way, so
    /// the layout an epoch without drafts lays out holds it for a kernel generation that starts
    /// drafting (`num_draft_tokens`), whose verifications write it in place.
    ///
    /// # Panics
    ///
    /// Refused for an overwritten context and for a context keyed by content ([`Self::content`]):
    /// a draft cache is appended at the request's positions and keyed by its prefix.
    #[must_use]
    pub fn draft(mut self) -> Self {
        assert!(
            self.appends && !self.content,
            "a draft cache is an appended context keyed by prefix, and this one is {}",
            if self.appends {
                "keyed by content"
            } else {
                "overwritten"
            }
        );
        self.draft = true;
        self
    }

    /// States that this context's fields hold the model's own encoding in the element types it
    /// declares (packed codes and their scales in containers of those types, which only the
    /// model's kernels read). The base stores every field in its declared type, and refuses a
    /// deployment that states another element type for its cache (`kv_cache_config.dtype`),
    /// which would store the fields in another width than the model's kernels address them by.
    /// A field of an undeclared context kept at every position is stored in the deployment's
    /// cache type instead; an overwritten context's fields keep their declared types either way.
    #[must_use]
    pub fn encoded(mut self) -> Self {
        self.encoded = true;
        self
    }

    /// The two halves a forward borrows: the positions earlier steps wrote, read-only, and the
    /// positions this step writes.
    pub fn split(&mut self) -> (&Tensor, &mut Tensor) {
        (&self.past, &mut self.present)
    }

    /// The declared fields lent for this content-keyed context on the current step: writable
    /// field views `[rows, ...dims]` on a write call, or read-only staged views `[tokens, ...dims]`
    /// on a read call (with `self.split().1` holding the `[tokens, 1]` U8 mask). Empty when the
    /// context is not lent for this step.
    pub fn content_fields(&mut self) -> Result<Vec<(String, Tensor)>> {
        if !self.present.is_bound() {
            return Ok(Vec::new());
        }
        let handles = base::context_content(self.present.handle())?;
        Ok(handles
            .into_iter()
            .map(|(name, handle)| (name, Tensor::from_handle(handle)))
            .collect())
    }

    fn new(bytes: usize, appends: bool) -> Self {
        Self {
            bytes,
            appends,
            window: None,
            content: false,
            layers: 0,
            fields: Vec::new(),
            strides: Vec::new(),
            ahead: 0,
            after: 0,
            draft: false,
            encoded: false,
            shards: Vec::new(),
            past: Tensor::unbound(),
            present: Tensor::unbound(),
        }
    }

    /// The declaration alone, as the base reads it.
    pub(crate) fn declaration(&self) -> Self {
        Self {
            window: self.window,
            content: self.content,
            layers: self.layers,
            fields: self.fields.clone(),
            strides: self.strides.clone(),
            ahead: self.ahead,
            after: self.after,
            draft: self.draft,
            encoded: self.encoded,
            shards: self.shards.clone(),
            ..Self::new(self.bytes, self.appends)
        }
    }

    /// Binds the two halves the base lent for a call.
    pub(crate) fn lend(&mut self, past: Tensor, present: Tensor) {
        self.past = past;
        self.present = present;
    }

    /// Bytes of one position of an appended context, or of the whole of an overwritten one.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Whether steps append to the context rather than overwrite it.
    pub fn appends(&self) -> bool {
        self.appends
    }

    /// The positions the context keeps, when it declares a window.
    pub fn kept(&self) -> Option<usize> {
        self.window
    }

    /// Whether the context is keyed by content rather than by prefix.
    pub fn keyed_by_content(&self) -> bool {
        self.content
    }

    /// The layers the context keeps.
    pub fn layers(&self) -> usize {
        self.layers
    }

    /// The fields each layer of the context keeps, in layout order: name, element type, and the
    /// extents of one entry, a position's of an appended context and one request's state of an
    /// overwritten one.
    pub fn fields(&self) -> &[(String, DType, Vec<usize>)] {
        &self.fields
    }

    /// The positions one entry of each field stands for, in the fields' order ([`Self::every`]).
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// The positions past the last one a step commits that the step writes ([`Self::ahead`]).
    pub fn ahead_positions(&self) -> usize {
        self.ahead
    }

    /// The input positions past its own that a position depends on ([`Self::after`]).
    pub fn after_positions(&self) -> usize {
        self.after
    }

    /// Whether the context is the model's draft cache ([`Self::draft`]).
    pub fn is_draft(&self) -> bool {
        self.draft
    }

    /// Whether the context's fields hold the model's own encoding in their declared element
    /// types ([`Self::encoded`]).
    pub fn is_encoded(&self) -> bool {
        self.encoded
    }

    /// How each field is split over the tensor-parallel group, in the fields' order
    /// ([`Self::shard`]): `None` for a field the model states no split of, and for every field
    /// of a declaration that states none.
    pub fn shard_of(&self, field: usize) -> Option<&Shard> {
        self.shards.get(field)?.as_ref()
    }
}

/// A range of one of the model's global axes, of `extent` entries: entries `start .. start +
/// count` (a rank's key/value heads of an attention layer's, its channels of a projection's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Slice {
    pub extent: usize,
    pub start: usize,
    pub count: usize,
}

impl Slice {
    /// The whole of an axis of `extent` entries.
    pub fn whole(extent: usize) -> Self {
        Self {
            extent,
            start: 0,
            count: extent,
        }
    }

    /// The part `split` holds of an axis of `extent` entries ([`Split::range`]).
    pub fn of(split: Split, extent: usize) -> Self {
        let range = split.range(extent);
        Self {
            extent,
            start: range.start,
            count: range.len(),
        }
    }
}

/// How one field of a context is split over the tensor-parallel group (DTensor's `Shard(dim)`):
/// dimension `dim` of the field's entry concatenates `slices`, each a range of one global axis,
/// in order ([`Context::shard`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shard {
    pub dim: usize,
    pub slices: Vec<Slice>,
}

/// The byte alignment of every page of an overwritten context's field in the device arena
/// ([`Field::pages`]): a multiple of every element size, and of the widest vector access a kernel
/// makes into a state.
pub const PAGE_ALIGN: usize = 256;

/// The value of a page column ([`Field::pages`]) that names no page: `u64::MAX`, which a kernel
/// reading the column as `int64` sees as −1.
pub const NO_PAGE: u64 = u64::MAX;

/// What a kernel of an operator over an overwritten context reads and writes of one layer in a
/// step: the batch's requests, and the field of the layer the operator keeps.
///
/// A request's state is one page of the device arena: the page at byte offset `pages[r]` holds
/// it, from element `pages[r] / element_size` of `arena`, the field's element-type view of the
/// whole arena, laid out as the field's extents state (heads, key and value widths, a
/// convolution's window). Every page offset is a multiple of [`PAGE_ALIGN`] bytes, so it divides
/// by any element size exactly. A request's new tokens are the first `queries[r]` of its span
/// `offsets[r] .. offsets[r + 1]` of the step, at the positions `lengths[r] − queries[r] ..
/// lengths[r]`; one that starts at position zero begins from a zero state, any other from its
/// page's, which keeps the state after its last token. When `checkpoints[r]` names a position
/// past the start and up to the end, the state after the token before it also goes into the
/// page at `checkpoint_pages[r]`.
///
/// The page columns hold each page's byte offset as a `u64`, all ones ([`NO_PAGE`]) for none. Their
/// element type is [`DType::I64`], the boundary's 64-bit integer, whose elements carry the
/// offsets bit for bit: a kernel reads an offset as an `int64`, and a negative one is no page. A
/// request whose page is none is padding, whose state the kernel neither reads nor writes.
#[derive(Debug)]
pub struct Field {
    /// `[requests + 1]` u32: where each request's span of tokens begins in the step, the total
    /// last.
    pub offsets: Tensor,
    /// `[requests]` u32: the tokens each request has seen, this step's included.
    pub lengths: Tensor,
    /// `[requests]` u32: the tokens each request advances by in this step, the first of its
    /// span; zero for a request of no tokens.
    pub queries: Tensor,
    /// `[requests]` page column: the byte offset in the arena of each request's page of this
    /// layer's field, [`NO_PAGE`] for a padding request.
    pub pages: Tensor,
    /// `[requests]` u32: the position each request keeps a checkpoint at, zero for none.
    pub checkpoints: Tensor,
    /// `[requests]` page column: the byte offset of the page the checkpoint at `checkpoints[r]`
    /// goes into, [`NO_PAGE`] where `checkpoints[r]` is zero.
    pub checkpoint_pages: Tensor,
    /// `[arena_bytes / element_size]`: the field's element-type view of the whole device arena,
    /// which the kernel writes in place, at the pages the step's columns name and nowhere else.
    pub arena: Tensor,
    /// `[tokens]` page column, bound only in a step that keeps a state after each token (a
    /// speculative verification): the byte offset of the page that receives the state after
    /// token `t`, [`NO_PAGE`] for none, so the state after the last accepted token is kept
    /// whatever the acceptance. A request's last token's page is its own `pages[r]`, which the
    /// kernel reads before it writes it; every earlier token's is another page of the request's
    /// state ring (`crate::progress`), which the commit makes the live one when that token is the
    /// last to stand. A kernel that reads the field once per request cannot serve such a step and
    /// refuses it.
    pub token_pages: Tensor,
    /// The positions one page of the context holds: every checkpoint lies at a multiple of it,
    /// so a kernel that advances in chunks of `c` positions keeps checkpoints at chunk ends only
    /// when `c` divides it.
    pub page: usize,
    /// The tokens of every request's span in a step of one stride (a decode, a verification of
    /// drafts), as [`Pages::span`] states it; zero for a packed step, whose requests may each
    /// advance by any number of tokens. A kernel chooses the algorithms it launches from it and
    /// each request's own count then picks its algorithm, so a request's numbers do not depend
    /// on what else the step holds.
    pub span: usize,
}

/// The field `name` of layer `layer` of the overwritten context whose present half is
/// `present`, lent for the step in progress. The field is the one the model declared under
/// `name` for the context; the base selects it by that name alone, so every kernel, built-in or
/// another package's, reads and writes the state through this one call.
///
/// # Errors
///
/// A tensor that is the present half of no overwritten context of the step, or a context that
/// declares no field `name`.
pub fn field(present: &Tensor, layer: usize, name: &str) -> Result<Field> {
    let (handles, facts) = base::context_field(present.handle(), layer, name)?;
    let [page, span] = facts[..] else {
        return Err(crate::Error::new(format!(
            "a context's field states its page and span, and the base stated {} facts",
            facts.len()
        )));
    };
    let [
        offsets,
        lengths,
        pages,
        checkpoints,
        checkpoint_pages,
        arena,
        token_pages,
        queries,
    ] = handles.try_into().map_err(|handles: Vec<u32>| {
        crate::Error::new(format!(
            "a context's field is eight tensors, and the base lent {}",
            handles.len()
        ))
    })?;

    Ok(Field {
        offsets: Tensor::from_handle(offsets),
        lengths: Tensor::from_handle(lengths),
        queries: Tensor::from_handle(queries),
        pages: Tensor::from_handle(pages),
        checkpoints: Tensor::from_handle(checkpoints),
        checkpoint_pages: Tensor::from_handle(checkpoint_pages),
        arena: Tensor::from_handle(arena),
        // Handle zero is the unbound tensor: the step keeps no state after each token.
        token_pages: if token_pages == 0 {
            Tensor::unbound()
        } else {
            Tensor::from_handle(token_pages)
        },
        page: page as usize,
        span: span as usize,
    })
}

/// What a kernel of an operator over an appended context reads and writes of one field of one
/// layer in a step: the field's entries over the pool's blocks, the blocks each row of the step
/// holds, and where the step's tokens go.
///
/// Row `r` of the step holds `lengths[r]` positions once the step has written its own, the last
/// `queries[r]` of them this step's: its queries are tokens `offsets[r] .. offsets[r] +
/// queries[r]` of the step, at positions `lengths[r] − queries[r] .. lengths[r]`, and a query
/// sees the positions up to its own. Position `p` of row `r` is in block `tables[r, p / page]`,
/// entry `(p mod page) / every` of it for a field of one entry every `every` positions
/// ([`Context::every`]). Token `t` writes its entry at slot `slots[t]`, the block times the
/// page plus the position's place in it, `u32::MAX` for a token that writes none.
///
/// A row's span is `offsets[r] .. offsets[r + 1]`. A packed step (a prefill) holds no tokens
/// between its rows' queries; a step of one stride (a decode, a verification of drafts) begins
/// row `r`'s span at `r · span`, its tokens past `queries[r]` being no row's.
#[derive(Debug)]
pub struct Pages {
    /// `[blocks, page / every, ..extents]`: the layer's entries of the field over the pool's
    /// blocks, in the element type the base stores the field in, which the kernel writes in
    /// place.
    pub blocks: Tensor,
    /// `[blocks]` F32, bound when the base stores the field in E4M3: each block's scale, which
    /// its entries were divided by.
    pub scales: Tensor,
    /// `[blocks]` U8, bound for a field the base publishes by block: whether a block of the
    /// field was written. A writer raises the flag of every block it writes into.
    pub written: Tensor,
    /// `[rows, width]` U32: the blocks each row holds, in position order.
    pub tables: Tensor,
    /// `[rows]` U32: the positions each row holds once the step's are written.
    pub lengths: Tensor,
    /// `[rows + 1]` U32: where each row's span of tokens begins, the step's tokens last.
    pub offsets: Tensor,
    /// `[rows]` U32: the queries each row holds in this step, the first of its span.
    pub queries: Tensor,
    /// `[tokens]` U32: the slot each token writes, `u32::MAX` for none.
    pub slots: Tensor,
    /// `[bytes]` U8: the kernel's transient memory, which the base reserves for the step and
    /// zeroes before its first use.
    pub workspace: Tensor,
    /// `[rows, width]` U32, entry for entry of `tables`: non-zero where the step may write the
    /// entry's block, zero where it only reads it (a shared block) and on the padding. A kernel
    /// that computes a token's slot from the tables itself writes no slot whose entry is zero.
    pub writable: Tensor,
    /// `[tokens, ..extents]` F32, bound for a field stored in E4M3 in a step of a stride above
    /// one (a verification of drafts): the step's entries, each token's unquantized entry, which
    /// the writer of the field keeps for every draft (a token past the first of its row's span)
    /// and the commit writes the drafts that stand from (`progress::CommitEntries`). A draft is
    /// quantized at its block's scale without growing it, so the entries a block commits depend
    /// on no draft the step rejects.
    pub entries: Tensor,
    /// The positions one block holds.
    pub page: usize,
    /// The tokens of every row's span in a step of one stride; zero for a packed step.
    pub span: usize,
}

/// Field `name` of layer `layer` of the appended context whose present half is `present`, lent
/// for the step in progress. The field is the one the model declared under `name`
/// ([`Context::append`]); the base selects it by that name alone, so every kernel, built-in or
/// another package's, reads and writes the context through this one call.
///
/// # Errors
///
/// A tensor that is the present half of no appended context of the step, or a context that
/// declares no field `name`.
pub fn pages(present: &Tensor, layer: usize, name: &str) -> Result<Pages> {
    let (handles, numbers) = base::context_pages(present.handle(), layer, name)?;
    let [
        blocks,
        scales,
        written,
        tables,
        lengths,
        offsets,
        queries,
        slots,
        workspace,
        writable,
        entries,
    ] = handles.try_into().map_err(|handles: Vec<u32>| {
        crate::Error::new(format!(
            "an appended context's field is eleven tensors, and the base lent {}",
            handles.len()
        ))
    })?;
    let [page, span] = numbers.try_into().map_err(|numbers: Vec<u64>| {
        crate::Error::new(format!(
            "an appended context's field states its page and span, and the base lent {} numbers",
            numbers.len()
        ))
    })?;

    // Handle zero is the unbound tensor: a field the base keeps no scales, flags or step
    // entries of.
    let lent = |handle: u32| match handle {
        0 => Tensor::unbound(),
        handle => Tensor::from_handle(handle),
    };
    Ok(Pages {
        blocks: Tensor::from_handle(blocks),
        scales: lent(scales),
        written: lent(written),
        tables: Tensor::from_handle(tables),
        lengths: Tensor::from_handle(lengths),
        offsets: Tensor::from_handle(offsets),
        queries: Tensor::from_handle(queries),
        slots: Tensor::from_handle(slots),
        workspace: Tensor::from_handle(workspace),
        writable: Tensor::from_handle(writable),
        entries: lent(entries),
        page: page as usize,
        span: span as usize,
    })
}

/// Copies pages of an overwritten context inside the device arena, every layer field in one
/// launch: for every row `r` whose `pick[r]` is non-negative and every field `f`,
/// `arena[into[f, r] ..][.. bytes[f]] = arena[from[f, pick[r]] ..][.. bytes[f]]`, where both
/// offsets name a page (are not [`NO_PAGE`]) and differ.
///
/// The base settles a request slot's state ring this way before the request's live block leaves
/// the runner (a lend to another engine, a switch to a shape of other rings): `into` is the
/// slots' live blocks, `from` their spare pages, and `pick` the spare that holds each slot's
/// state, −1 for a slot whose live block holds it already (`crate::progress`). The page columns
/// are I64 holding byte offsets, as [`Field`] states them.
pub struct CopyPages;

/// The arguments of [`CopyPages`].
pub struct CopyPagesArgs<'a> {
    /// `[arena bytes]` U8: the device arena, written in place at the pages `into` names.
    pub arena: &'a mut Tensor,
    /// `[fields, rows]` page column: each row's page of each field that receives a copy.
    pub into: &'a Tensor,
    /// `[fields, sources]` page column: the pages a row's copy may come from.
    pub from: &'a Tensor,
    /// `[rows]` I32: the column of `from` each row's copy comes from, −1 for none.
    pub pick: &'a Tensor,
    /// `[fields]` I64: the bytes of one page of each field.
    pub bytes: &'a Tensor,
    /// The bytes of the largest page of any field: no entry of `bytes` exceeds it, so a call
    /// writes at most `fields · rows · page` bytes of the arena, which its shapes and this value
    /// state before any column is read (the per-operator comparison of an update carves that
    /// much, and refuses a call whose page sizes exceed it).
    pub page: u64,
}

impl crate::kernel::Op for CopyPages {
    const NAME: &'static str = crate::abi::OP_COPY_PAGES;
    type Args<'a> = CopyPagesArgs<'a>;

    fn arguments<'a>(arguments: &'a mut CopyPagesArgs<'_>) -> Vec<crate::kernel::Arg<'a>> {
        use crate::kernel::Arg;

        vec![
            Arg::Write(arguments.arena),
            Arg::Read(arguments.into),
            Arg::Read(arguments.from),
            Arg::Read(arguments.pick),
            Arg::Read(arguments.bytes),
            Arg::Integer(i128::from(arguments.page)),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<crate::kernel::Arg<'a>>) -> Result<CopyPagesArgs<'a>> {
        let [arena, into, from, pick, bytes, page] = crate::kernel::listed(Self::NAME, arguments)?;
        Ok(CopyPagesArgs {
            arena: arena.write()?,
            into: into.read()?,
            from: from.read()?,
            pick: pick.read()?,
            bytes: bytes.read()?,
            page: page.integer()?,
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::panic::catch_unwind;

    use super::*;
    use crate::abi;

    fn keys() -> Context {
        Context::append(2, &[("keys", DType::Bf16, &[4, 64])])
    }

    fn state() -> Context {
        Context::overwrite(2, &[("state", DType::F32, &[4, 64, 64])])
    }

    #[test]
    fn an_appended_context_declares_positions_ahead_and_after_as_the_base_reads_them() {
        let context = keys().ahead(3).after(1);
        assert_eq!(context.ahead_positions(), 3);
        assert_eq!(context.after_positions(), 1);

        // The base reads the declaration from its wire encoding.
        let read: Context = abi::decode(&abi::encode(&context.declaration()).unwrap()).unwrap();
        assert_eq!(read.ahead_positions(), 3);
        assert_eq!(read.after_positions(), 1);

        // Undeclared, neither reaches past the committed positions.
        assert_eq!(keys().ahead_positions(), 0);
        assert_eq!(keys().after_positions(), 0);

        // A content context may still be written ahead; zero positions is the default anywhere.
        assert_eq!(keys().content().ahead(2).ahead_positions(), 2);
        assert_eq!(state().ahead(0).after(0).ahead_positions(), 0);
    }

    /// A shard crosses to the base with its declaration: the field it splits, the dimension and
    /// the slices in their order; a field the model states no shard of reads as none.
    #[test]
    fn a_field_s_shard_reaches_the_base_with_the_declaration() {
        let window = Context::overwrite(
            2,
            &[
                ("window", DType::Bf16, &[3, 128]),
                ("matrices", DType::F32, &[4, 64, 64]),
            ],
        )
        .shard(
            "window",
            1,
            &[
                Slice::of(Split { parts: 2, index: 1 }, 64),
                Slice::of(Split { parts: 2, index: 1 }, 64),
                Slice::of(Split { parts: 2, index: 1 }, 128),
            ],
        );

        let read: Context = abi::decode(&abi::encode(&window.declaration()).unwrap()).unwrap();
        let shard = read.shard_of(0).unwrap();
        assert_eq!(shard.dim, 1);
        assert_eq!(
            shard.slices,
            [
                Slice {
                    extent: 64,
                    start: 32,
                    count: 32
                },
                Slice {
                    extent: 64,
                    start: 32,
                    count: 32
                },
                Slice {
                    extent: 128,
                    start: 64,
                    count: 64
                },
            ]
        );
        assert_eq!(read.shard_of(1), None);
        assert_eq!(keys().shard_of(0), None);
    }

    /// A shard's slices hold exactly the entries of the dimension they split, of a field the
    /// context declares.
    #[test]
    fn a_shard_that_does_not_cover_its_dimension_is_refused() {
        let heads = |count| Slice {
            extent: 8,
            start: 0,
            count,
        };
        assert!(catch_unwind(|| keys().shard("keys", 0, &[heads(3)])).is_err());
        assert!(catch_unwind(|| keys().shard("keys", 2, &[heads(4)])).is_err());
        assert!(catch_unwind(|| keys().shard("values", 0, &[heads(4)])).is_err());
        assert!(catch_unwind(|| keys().shard("keys", 0, &[])).is_err());
        assert_eq!(
            keys()
                .shard("keys", 0, &[heads(4)])
                .shard_of(0)
                .unwrap()
                .slices,
            [heads(4)]
        );
    }

    #[test]
    fn a_draft_cache_and_an_encoding_are_declared_as_the_base_reads_them() {
        let context = keys().draft().encoded();
        let read: Context = abi::decode(&abi::encode(&context.declaration()).unwrap()).unwrap();
        assert!(read.is_draft() && read.is_encoded());

        // Undeclared, a context is neither.
        let read: Context = abi::decode(&abi::encode(&keys().declaration()).unwrap()).unwrap();
        assert!(!read.is_draft() && !read.is_encoded());

        // A draft cache is appended and keyed by prefix, in either order of declaration.
        assert!(catch_unwind(|| state().draft()).is_err());
        assert!(catch_unwind(|| keys().content().draft()).is_err());
        assert!(catch_unwind(|| keys().draft().content()).is_err());
    }

    #[test]
    fn a_context_that_keeps_no_positions_or_is_keyed_by_content_refuses_them() {
        // An overwritten context keeps a request's state, not positions.
        assert!(catch_unwind(|| state().ahead(1)).is_err());
        assert!(catch_unwind(|| state().after(1)).is_err());

        // A context keyed by its call's input depends on no input after its positions, in
        // either order of declaration.
        assert!(catch_unwind(|| keys().content().after(1)).is_err());
        assert!(catch_unwind(|| keys().after(1).content()).is_err());
    }
}
