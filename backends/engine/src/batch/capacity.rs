//! What a worker group's workers serve, stated once by them when they are ready.
//!
//! A rank builds its group's statement from its runners, its buckets and its cache; the
//! scheduler that drives the group schedules within it. The statement crosses processes when a
//! group has ranks on another host: the peer's response to the session the scheduler node relays
//! carries what its ranks state (`MainProcessResponse::Placed`).

use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};
use std::sync::OnceLock;

use proto::config::KvCacheConfig;
use proto::request::ImageEncoder;
use serde::{Deserialize, Serialize};

use super::cache::ContextPolicy;
use super::{ScheduleOutput, Shape};

mod serde_keys {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(
        keys: &[storage::Key],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let raw: Vec<[u8; 32]> = keys.iter().map(|k| k.0).collect();
        raw.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<storage::Key>, D::Error> {
        let raw = Vec::<[u8; 32]>::deserialize(deserializer)?;
        Ok(raw.into_iter().map(storage::Key).collect())
    }
}

/// What a worker group's workers serve, stated once by them when they are ready.
///
/// Immutable after construction, and every rank of a group states the same value. The sizes are
/// the workers' for the model, from which the scheduler sizes every sized block.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Capacity {
    /// Per served function name, the requests the stage serving it holds at once: the slots of
    /// a token function, one for an exclusive stage, or the tasks of a host task pool. Every
    /// served function states at least one row.
    pub functions: BTreeMap<String, u32>,
    /// Request slots the group holds at once.
    pub slots: u32,
    /// The cache groups with their kind, block size, window and seeds, and the state and boundary
    /// intervals, from which keys and the block rules are computed; `None` for a group that holds
    /// no cache.
    pub kv_cache: Option<KvCacheConfig>,
    /// The model's cache groups, in class order: class `c` of the session is cache group `c`,
    /// with its retention kind (a sliding window's window) and its block size in tokens. Empty
    /// for a group that holds no cache.
    pub cache_groups: Vec<(ContextPolicy, u32)>,
    /// The page seed of each cache group, in class order (`storage::key::page_seed` of the
    /// group's page identity: the weights that compute its pages and their layout), which,
    /// bound to the numerics the serving kernels compute with (`super::Numerics::key`), roots
    /// the key chains of the group's blocks. Empty for a group that holds no cache.
    #[serde(with = "serde_keys")]
    pub seeds: Vec<storage::Key>,
    /// The shapes the group's workers captured; a batch must fit one of them.
    pub buckets: CapturedShapes,
    /// The longest sequence a request may reach on the group, in tokens.
    pub max_model_len: u32,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    /// The token ids before a row's first token the group's model reads
    /// (`ops::family::TokenHistory::width`), which a request's first row on a slot states
    /// (`crate::batch::NewSlot::context`); zero for a model that reads no token ids.
    pub token_history: u32,
    /// The bytes of one token of an encoder output the group computes; 0 when it encodes nothing.
    pub feature_bytes: u32,
    /// The identity of the weights that compute the group's encoder outputs (a chat image's
    /// features): `storage::key::encoder_output`'s `identity`.
    pub encoder_identity: String,
    /// The calls of one request the group holds unresolved at once: the bound on a request's
    /// pipelined decodes, `min(queue_depth * calls, max(queue_depth, 2))` for batches of up to
    /// `calls` calls (`crate::storage::capacity::CapacityPlanner::call_window`).
    pub call_window: u32,
    /// Encoder functions served by this group, keyed by [`ImageEncoder`] kind.
    #[serde(default)]
    pub encoders: BTreeMap<ImageEncoder, String>,
}

impl Capacity {
    /// Whether the workers serve `function`.
    pub fn serves(&self, function: &str) -> bool {
        self.functions.contains_key(function)
    }

    /// Maximum concurrent requests held by the stage serving `function` (0 if unserved).
    pub fn rows(&self, function: &str) -> u32 {
        self.functions.get(function).copied().unwrap_or(0)
    }

    /// The ingest (prefill) function name served by this group, if any.
    pub fn ingest_function(&self) -> Option<&str> {
        self.first_served(|symbol| symbol.prefill)
    }

    /// The progress (decode or speculative verify) function name served by this group, if any.
    pub fn progress_function(&self) -> Option<&str> {
        self.first_served(|symbol| symbol.progress)
    }

    /// The function of the earliest shape, in the order the workers captured them, that
    /// `first` finds in its function's entry and whose function the workers serve.
    fn first_served(&self, first: impl Fn(&Symbol) -> Option<usize>) -> Option<&str> {
        self.buckets
            .symbols()
            .iter()
            .filter(|symbol| self.serves(&symbol.function))
            .filter_map(|symbol| Some((first(symbol)?, symbol.function.as_str())))
            .min_by_key(|(position, _)| *position)
            .map(|(_, function)| function)
    }

    /// The speculative verification function name served by this group, if any.
    pub fn verify_function(&self) -> Option<&str> {
        self.first_served(|symbol| symbol.verify)
    }

    /// The encoder function name serving `kind`, if this group serves it.
    pub fn encoder_function(&self, kind: ImageEncoder) -> Option<&str> {
        self.encoders
            .get(&kind)
            .filter(|name| self.serves(name))
            .map(String::as_str)
    }

    /// Whether this group serves any encoder function.
    pub fn serves_encoder(&self) -> bool {
        self.encoders.values().any(|name| self.serves(name))
    }

    /// Whether `function` is an ingest function on this group.
    pub fn is_ingest(&self, function: &str) -> bool {
        self.buckets
            .symbol(function)
            .is_some_and(|symbol| symbol.prefill.is_some())
    }

    /// Whether `function` is a progress (decode or verify) function on this group.
    pub fn is_progress(&self, function: &str) -> bool {
        self.buckets
            .symbol(function)
            .is_some_and(|symbol| symbol.progress.is_some())
    }

    /// Whether `function` is a speculative verification function on this group.
    pub fn is_verify(&self, function: &str) -> bool {
        self.buckets
            .symbol(function)
            .is_some_and(|symbol| symbol.verify.is_some())
    }

    /// Whether `function` is an encoder function on this group.
    pub fn is_encoder(&self, function: &str) -> bool {
        self.encoders.values().any(|name| name == function)
            || self
                .buckets
                .symbol(function)
                .is_some_and(|symbol| symbol.host)
    }

    /// The [`ImageEncoder`] kind served by `function`, if any.
    pub fn encoder_kind(&self, function: &str) -> Option<ImageEncoder> {
        self.encoders
            .iter()
            .find_map(|(kind, name)| (name == function).then_some(*kind))
    }

    /// Whether `function` is a device token-step function (ingest or progress) on this group.
    pub fn is_token_function(&self, function: &str) -> bool {
        self.is_ingest(function) || self.is_progress(function)
    }

    /// Whether this group serves at least one token-step function.
    pub fn serves_tokens(&self) -> bool {
        self.ingest_function().is_some() || self.progress_function().is_some()
    }

    /// Whether `batch`, a batch of `function` being formed, still fits a bucket the workers
    /// captured with one more call: its rows stay within `max(1, min(largest rows, slots))`, the
    /// largest rows over the buckets of the function. A function no bucket names runs one call per
    /// batch. A host stage's bucket bounds nothing, since the stage serves however many calls
    /// arrive one after another. The batch's tokens are bounded by the step's token budget, which
    /// is within the widest bucket.
    pub fn holds(&self, batch: &ScheduleOutput, function: &str) -> bool {
        if self.is_encoder(function) {
            return true;
        }
        let symbol = self.buckets.symbol(function);
        if symbol.is_some_and(|symbol| symbol.host) {
            return true;
        }

        let largest = symbol.map_or(0, |symbol| symbol.rows);
        let rows = u32::try_from(batch.requests.len()).unwrap_or(u32::MAX);
        rows < largest.min(self.slots).max(1)
    }
}

/// The shapes a group's workers captured, in the order they captured them, with what each
/// function they name is on the group: a symbol table (Aho, Lam, Sethi and Ullman, *Compilers*,
/// §2.7) derived from the shapes on its first read and dropped by every write to them, so a
/// question about a function reads the few functions the shapes name rather than every shape.
#[derive(Clone, Default)]
pub struct CapturedShapes {
    shapes: Vec<Shape>,
    symbols: OnceLock<Vec<Symbol>>,
}

/// What the shapes of one function state about it, each position the index of the earliest
/// shape that states it.
#[derive(Clone, Debug)]
struct Symbol {
    function: String,
    /// A prefill shape: the function ingests prompts.
    prefill: Option<usize>,
    /// A progress shape: the function decodes or verifies.
    progress: Option<usize>,
    /// A progress shape of more tokens than rows: the function verifies drafts.
    verify: Option<usize>,
    /// A host stage's shape.
    host: bool,
    /// The most rows of any of its shapes.
    rows: u32,
}

impl CapturedShapes {
    /// The entry of `function`, `None` for a function no shape names.
    fn symbol(&self, function: &str) -> Option<&Symbol> {
        self.symbols()
            .iter()
            .find(|symbol| symbol.function == function)
    }

    /// Every function the shapes name, in the order of the first shape of each.
    fn symbols(&self) -> &[Symbol] {
        self.symbols.get_or_init(|| {
            let mut symbols: Vec<Symbol> = Vec::new();
            for (position, shape) in self.shapes.iter().enumerate() {
                let index = match symbols
                    .iter()
                    .position(|symbol| symbol.function == shape.function)
                {
                    Some(index) => index,
                    None => {
                        symbols.push(Symbol {
                            function: shape.function.to_string(),
                            prefill: None,
                            progress: None,
                            verify: None,
                            host: false,
                            rows: 0,
                        });
                        symbols.len() - 1
                    }
                };
                let symbol = &mut symbols[index];
                if shape.is_prefill() {
                    symbol.prefill.get_or_insert(position);
                }
                if shape.mode.progress {
                    symbol.progress.get_or_insert(position);
                    if shape.tokens > shape.rows {
                        symbol.verify.get_or_insert(position);
                    }
                }
                symbol.host |= shape.mode.host;
                symbol.rows = symbol.rows.max(shape.rows);
            }
            symbols
        })
    }

    /// The shapes, without the table derived from them.
    pub fn into_inner(self) -> Vec<Shape> {
        self.shapes
    }
}

impl Deref for CapturedShapes {
    type Target = Vec<Shape>;

    fn deref(&self) -> &Vec<Shape> {
        &self.shapes
    }
}

/// A write to the shapes drops the table derived from them; the next read derives it again.
impl DerefMut for CapturedShapes {
    fn deref_mut(&mut self) -> &mut Vec<Shape> {
        self.symbols.take();
        &mut self.shapes
    }
}

impl From<Vec<Shape>> for CapturedShapes {
    fn from(shapes: Vec<Shape>) -> Self {
        Self {
            shapes,
            symbols: OnceLock::new(),
        }
    }
}

impl FromIterator<Shape> for CapturedShapes {
    fn from_iter<I: IntoIterator<Item = Shape>>(shapes: I) -> Self {
        Vec::from_iter(shapes).into()
    }
}

impl<'a> IntoIterator for &'a CapturedShapes {
    type Item = &'a Shape;
    type IntoIter = std::slice::Iter<'a, Shape>;

    fn into_iter(self) -> Self::IntoIter {
        self.shapes.iter()
    }
}

impl PartialEq for CapturedShapes {
    fn eq(&self, other: &Self) -> bool {
        self.shapes == other.shapes
    }
}

impl PartialEq<Vec<Shape>> for CapturedShapes {
    fn eq(&self, other: &Vec<Shape>) -> bool {
        self.shapes == *other
    }
}

impl PartialEq<CapturedShapes> for Vec<Shape> {
    fn eq(&self, other: &CapturedShapes) -> bool {
        *self == other.shapes
    }
}

impl std::fmt::Debug for CapturedShapes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.shapes.fmt(formatter)
    }
}

/// The shapes cross processes as their list alone; the receiver derives its table again.
impl Serialize for CapturedShapes {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.shapes.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CapturedShapes {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::<Shape>::deserialize(deserializer).map(Self::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::StepMode;

    /// A group serving `functions` at four rows each, its shapes `shapes`.
    fn serving(functions: &[&str], shapes: Vec<Shape>) -> Capacity {
        Capacity {
            functions: functions.iter().map(|&name| (name.to_owned(), 4)).collect(),
            slots: 4,
            buckets: shapes.into(),
            ..Capacity::default()
        }
    }

    #[test]
    fn a_function_is_what_its_shapes_state() {
        let capacity = serving(
            &["prefill", "decode", "verify"],
            vec![
                Shape::decode(2, false),
                Shape::prefill(4, 512, StepMode::PREFILL_OUTPUT),
                Shape::decode(4, false),
                Shape::verify(4, 16, false),
            ],
        );

        assert!(capacity.is_ingest("prefill") && !capacity.is_progress("prefill"));
        assert!(capacity.is_progress("decode") && !capacity.is_verify("decode"));
        assert!(capacity.is_progress("verify") && capacity.is_verify("verify"));
        assert!(!capacity.is_token_function("encode_image"));
        assert_eq!(capacity.ingest_function(), Some("prefill"));
        // The earliest progress shape is a decode's.
        assert_eq!(capacity.progress_function(), Some("decode"));
        assert_eq!(capacity.verify_function(), Some("verify"));
    }

    #[test]
    fn a_write_to_the_shapes_changes_what_the_functions_are() {
        let mut capacity = serving(&["prefill", "decode"], vec![Shape::decode(4, false)]);
        assert!(!capacity.is_ingest("prefill"));
        assert_eq!(capacity.ingest_function(), None);

        capacity
            .buckets
            .push(Shape::prefill(4, 512, StepMode::PREFILL_OUTPUT));
        assert!(capacity.is_ingest("prefill"));
        assert_eq!(capacity.ingest_function(), Some("prefill"));

        capacity.buckets = vec![Shape::prefill(4, 512, StepMode::PREFILL_OUTPUT)].into();
        assert!(!capacity.is_progress("decode"));
        assert_eq!(capacity.progress_function(), None);
    }

    #[test]
    fn a_function_the_workers_do_not_serve_is_no_group_function() {
        // The shapes name a decode the group's stages do not hold.
        let capacity = serving(&["prefill"], vec![Shape::decode(4, false)]);

        assert!(capacity.is_progress("decode"));
        assert_eq!(capacity.progress_function(), None);
    }
}
