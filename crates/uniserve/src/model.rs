//! The model interface: what to compute.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::checkpoint::Checkpoint;
use crate::context::Context;
use crate::mesh::DeviceMesh;
use crate::request::Request;
use crate::tensor::Tensor;

/// The contexts one request keeps on the device, as a struct of them. `#[derive(State)]`
/// implements this for a struct whose fields are [`Context`]s.
pub trait State {
    /// Every context of the state with its field's name.
    fn contexts(&mut self) -> Vec<(&'static str, &mut Context)>;
}

impl<A: State, B: State> State for (A, B) {
    fn contexts(&mut self) -> Vec<(&'static str, &mut Context)> {
        let mut contexts = self.0.contexts();
        contexts.extend(self.1.contexts());

        contexts
    }
}

impl State for () {
    fn contexts(&mut self) -> Vec<(&'static str, &mut Context)> {
        Vec::new()
    }
}

/// A model: it opens from a checkpoint, declares what a request keeps on the device, says what
/// each request computes next, and computes one step of a batch.
pub trait Model: Sized + 'static {
    /// The contexts of one request.
    type State: State;

    /// Opens the model on one rank, from the checkpoint and the rank's place in the mesh.
    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self>;

    /// Declares the contexts of a request. The base does every memory operation from this.
    fn state(&self) -> Self::State;

    /// What the request computes next: which function, and how many tokens wait for it.
    /// `None` ends the request.
    fn next(&self, request: &Request) -> Option<Call>;

    /// One step of a batch. It depends on the batch's shape only, so a runner may capture it
    /// once and replay it.
    fn forward(&self, batch: &mut Batch<Self::State>) -> Result<Outputs>;

    /// The logits of `hidden`, rows of the last hidden states a step returned
    /// ([`Outputs::hidden`]): `[rows, vocabulary]` FP32, each row the distribution of the token
    /// after its own.
    ///
    /// The base scores a prompt through it (a request's `prompt_logprobs`): the step chooses the
    /// tokens of [`Batch::logits`] alone, and the base projects every prompt token's hidden state
    /// a few rows at a time, so no step holds the logits of every token at once. Over a tensor
    /// split every rank of the group is called with its copy of the same rows. A model that
    /// scores no prompt keeps the default, which refuses.
    fn compute_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let _ = hidden;
        Err(crate::Error::new(
            "the model computes no logits of hidden states, so it scores no prompt",
        ))
    }
}

/// What a request computes next: a function of the model and the tokens that wait for it. How
/// many of them a step computes is the schedule's decision.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Call {
    function: Cow<'static, str>,
    tokens: u32,
}

impl Call {
    /// `tokens` tokens waiting for the model's function `function`.
    pub fn new(function: &'static str, tokens: u32) -> Self {
        Self {
            function: Cow::Borrowed(function),
            tokens,
        }
    }

    /// `tokens` tokens waiting for the function named `function`, a name the base read.
    pub fn named(function: String, tokens: u32) -> Self {
        Self {
            function: Cow::Owned(function),
            tokens,
        }
    }

    /// The same tokens for another function of the model.
    pub fn function(&self, function: &'static str) -> Self {
        Self {
            function: Cow::Borrowed(function),
            tokens: self.tokens,
        }
    }

    /// The function the call names.
    pub fn name(&self) -> &str {
        &self.function
    }

    /// The tokens that wait.
    pub fn tokens(&self) -> u32 {
        self.tokens
    }
}

/// One step's batch on one rank: the requests a schedule put together, their tokens, and their
/// contexts lent for the step.
#[derive(Debug)]
pub struct Batch<'step, S = ()> {
    /// The token ids of the step, every request's after the previous one's.
    pub ids: &'step Tensor,
    /// The position of each token in its request, `[tokens]`; or, for a step lent the rows of a
    /// context keyed by content whose rows take a position on several rotary axes (an image's
    /// rows: time, row and column), each token's coordinates, `[axes, tokens]`: a token the
    /// context holds no row at takes its position on every axis.
    pub positions: &'step Tensor,
    /// Where each request's tokens begin in `ids`, with the total after the last.
    pub offsets: &'step Tensor,
    /// The tokens of the step whose next token is chosen: each request's last, and every
    /// position a verification step checks.
    pub logits: &'step Tensor,
    /// Each request's sampling parameters and seed, from its record.
    pub sampling: &'step Tensor,
    /// The batch's requests in its order: what a function reads of their records beyond the
    /// tensors, such as the steps a request computed ([`Request::generated`]) and the fields its
    /// client stated ([`Request::extra`]).
    pub requests: &'step [Request],
    /// The requests' contexts: what earlier steps wrote and what this step writes.
    pub state: &'step mut S,
    pub(crate) function: &'step str,
    pub(crate) id: u32,
}

impl<S> Batch<'_, S> {
    /// The same batch with one part of its state, for a model that wraps another.
    pub fn part<T>(&mut self, part: impl FnOnce(&mut S) -> &mut T) -> Batch<'_, T> {
        Batch {
            ids: self.ids,
            positions: self.positions,
            offsets: self.offsets,
            logits: self.logits,
            sampling: self.sampling,
            requests: self.requests,
            state: part(self.state),
            function: self.function,
            id: self.id,
        }
    }

    /// The function of the model this step runs.
    pub fn function(&self) -> &str {
        self.function
    }
}

/// What a step produced. In a message its tensors are their handles.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Outputs {
    pub(crate) tokens: Option<Tensor>,
    pub(crate) commit: Option<Tensor>,
    pub(crate) hidden: Option<Tensor>,
    pub(crate) named: Vec<(Cow<'static, str>, Tensor)>,
}

impl Outputs {
    /// The token the function chose at each position of the step. The base appends them to
    /// the requests' records; sampling is the function's own, an operator like any other.
    pub fn tokens(tokens: Tensor) -> Self {
        Self {
            tokens: Some(tokens),
            ..Self::default()
        }
    }

    /// States which positions of the step are committed: one flag a position, in the step's
    /// order. The base keeps the committed positions of every appended context in order and
    /// drops the others, and records the tokens of the committed positions only. Without it
    /// every position is committed.
    pub fn commit(mut self, positions: Tensor) -> Self {
        self.commit = Some(positions);
        self
    }

    /// The chosen tokens, when the function stated them.
    pub fn chosen(&self) -> Option<&Tensor> {
        self.tokens.as_ref()
    }

    /// The commit flags, when the function stated them.
    pub fn committed(&self) -> Option<&Tensor> {
        self.commit.as_ref()
    }

    /// Every named output, in the order the function stated them.
    pub fn outputs(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.named
            .iter()
            .map(|(name, tensor)| (name.as_ref(), tensor))
    }

    /// Adds the last hidden state of every token, for a model that wraps this one.
    pub fn hidden(mut self, hidden: Tensor) -> Self {
        self.hidden = Some(hidden);
        self
    }

    /// The last hidden states, when the function stated them.
    pub fn last_hidden(&self) -> Option<&Tensor> {
        self.hidden.as_ref()
    }

    /// Adds an output the base records with each request under `name`; a schedule reads it at
    /// the next step with [`Request::output`].
    pub fn with(mut self, name: &'static str, values: Tensor) -> Self {
        self.named.push((Cow::Borrowed(name), values));
        self
    }

    /// The output named `name`, when the function stated one.
    pub fn named(&self, name: &str) -> Option<&Tensor> {
        self.named
            .iter()
            .find(|(named, _)| named == name)
            .map(|(_, tensor)| tensor)
    }
}
