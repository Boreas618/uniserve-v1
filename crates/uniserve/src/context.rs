//! Contexts: what one request keeps on the device between steps.
//!
//! A context is tensors a model's functions wrote for a request at earlier steps and read at
//! later ones: an attention layer's keys and values, a recurrent layer's state, a diffusion
//! latent, an encoder's output. It is a function of the request's record, so the base may drop
//! it and have the model compute it again.
//!
//! A model declares each context by answering two questions, and the base does every memory
//! operation from the answers: it looks up what other requests already computed, grows the
//! context by what the schedule grants, publishes what is final, and reclaims what is dropped.
//!
//! | Question | Answer | What the base does with it |
//! | --- | --- | --- |
//! | Does a written position change later? | No: [`Context::append`] | A full page is published and other requests map it |
//! | | Yes: [`Context::overwrite`] | The context is private; a copy is published at page boundaries |
//! | What does a position depend on? | Every input up to it: the default | The key is the digest of the input prefix |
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

use serde::{Deserialize, Serialize};

use crate::tensor::Tensor;

/// One context of a request, as a model declares it in [`Model::state`](crate::model::Model::state)
/// and as the base lends it in a batch. The declaration crosses to the base; the two halves are
/// the base's, lent for one call.
#[derive(Debug, Serialize, Deserialize)]
pub struct Context {
    bytes: usize,
    appends: bool,
    window: Option<usize>,
    content: bool,
    /// What earlier steps wrote: read-only in a forward.
    #[serde(skip, default = "Tensor::unbound")]
    past: Tensor,
    /// What this step writes.
    #[serde(skip, default = "Tensor::unbound")]
    present: Tensor,
}

impl Context {
    /// A context that every step appends to: `bytes` for each position, which no later step
    /// changes.
    pub fn append(bytes: usize) -> Self {
        Self::new(bytes, true)
    }

    /// A context of `bytes` that every step overwrites in place.
    pub fn overwrite(bytes: usize) -> Self {
        Self::new(bytes, false)
    }

    /// Keeps the last `positions` positions only: the context window of a layer that attends
    /// no further back.
    pub fn window(mut self, positions: usize) -> Self {
        self.window = Some(positions);
        self
    }

    /// States that a position depends only on the input of the call that wrote it, so requests
    /// with the same input share it whatever preceded it.
    pub fn content(mut self) -> Self {
        self.content = true;
        self
    }

    /// The two halves a forward borrows: the positions earlier steps wrote, read-only, and the
    /// positions this step writes.
    pub fn split(&mut self) -> (&Tensor, &mut Tensor) {
        (&self.past, &mut self.present)
    }

    fn new(bytes: usize, appends: bool) -> Self {
        Self {
            bytes,
            appends,
            window: None,
            content: false,
            past: Tensor::unbound(),
            present: Tensor::unbound(),
        }
    }

    /// The declaration alone, as the base reads it.
    pub(crate) fn declaration(&self) -> Self {
        Self {
            window: self.window,
            content: self.content,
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
}
