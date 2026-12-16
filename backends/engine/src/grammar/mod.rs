//! Byte-level context-free grammar compiler and vocabulary-masking matcher for constrained
//! decoding (`json_object`, `json_schema`, `regex`, `choice`, and required/named tool calls).
//!
//! Grammars operate over UTF-8 bytes so any BPE, Unigram, or byte-level tokenizer can be masked
//! directly through a precomputed vocabulary byte trie ([`VocabIndex`]) without re-decoding the
//! entire vocabulary at every sampling step.

pub mod json_schema;
pub mod matcher;
pub mod regex;
pub mod tools;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

pub use json_schema::{compile_json_object, compile_json_schema};
pub use matcher::{GrammarMatcher, VocabIndex};
pub use regex::{compile_choice, compile_regex};
pub use tools::{
    ToolCallFormat, ToolChoiceConstraint, ToolDef, compile_tool_call, parse_tools_json,
};

/// Compact 256-bit set of allowed single byte values.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ByteSet([u64; 4]);

impl ByteSet {
    /// Empty byte set.
    pub const EMPTY: Self = Self([0; 4]);

    /// Full byte set (`0x00..=0xFF`).
    pub const ALL: Self = Self([u64::MAX; 4]);

    /// Single-byte set `{byte}`.
    pub const fn single(byte: u8) -> Self {
        let mut words = [0u64; 4];
        words[(byte >> 6) as usize] = 1u64 << (byte & 63);
        Self(words)
    }

    /// Inclusive byte range `start..=end`.
    pub fn range(start: u8, end: u8) -> Self {
        let mut set = Self::EMPTY;
        if start <= end {
            for b in start..=end {
                set.insert(b);
            }
        }
        set
    }

    /// Set from an iterator of bytes.
    pub fn from_bytes(bytes: impl IntoIterator<Item = u8>) -> Self {
        let mut set = Self::EMPTY;
        for b in bytes {
            set.insert(b);
        }
        set
    }

    /// Inserts `byte`.
    #[inline]
    pub fn insert(&mut self, byte: u8) {
        self.0[(byte >> 6) as usize] |= 1u64 << (byte & 63);
    }

    /// Removes `byte`.
    #[inline]
    pub fn remove(&mut self, byte: u8) {
        self.0[(byte >> 6) as usize] &= !(1u64 << (byte & 63));
    }

    /// Whether `byte` is a member.
    #[inline]
    pub const fn contains(self, byte: u8) -> bool {
        (self.0[(byte >> 6) as usize] & (1u64 << (byte & 63))) != 0
    }

    /// Union of `self` and `other`.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self([
            self.0[0] | other.0[0],
            self.0[1] | other.0[1],
            self.0[2] | other.0[2],
            self.0[3] | other.0[3],
        ])
    }

    /// Complement over all 256 byte values.
    #[inline]
    pub const fn complement(self) -> Self {
        Self([!self.0[0], !self.0[1], !self.0[2], !self.0[3]])
    }

    /// Whether no byte is in the set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }
}

impl fmt::Debug for ByteSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ByteSet({:016x?})", self.0)
    }
}

/// Identifier of a non-terminal rule inside a [`Grammar`].
pub type RuleId = u32;

/// One element in a context-free grammar production.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Symbol {
    /// Any single byte in the set.
    Byte(ByteSet),
    /// Exact non-empty byte sequence.
    Literal(Vec<u8>),
    /// Reference to another rule in the grammar.
    Ref(RuleId),
}

/// One alternative sequence of symbols for a non-terminal. Empty means epsilon (`ε`).
pub type Production = Vec<Symbol>;

/// Failure while compiling or validating a constrained decoding specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrammarError {
    pub message: String,
}

impl GrammarError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for GrammarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for GrammarError {}

/// Compiled byte-level context-free grammar ready for incremental token-mask matching.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grammar {
    rules: Vec<Vec<Production>>,
    start: RuleId,
    /// Precomputed nullable flag for every rule (`nullable[r]` iff `r =>* ε`).
    nullable: Vec<bool>,
}

impl Grammar {
    /// Constructs a grammar from its rule table and start rule, computing nullability and
    /// verifying that all rule references are in bounds and the start rule is productive.
    ///
    /// # Errors
    ///
    /// Returns [`GrammarError`] if the grammar is empty, references an out-of-bounds rule, or
    /// defines an empty (unsatisfiable) language.
    pub fn new(rules: Vec<Vec<Production>>, start: RuleId) -> Result<Self, GrammarError> {
        let count = rules.len();
        if count == 0 || (start as usize) >= count {
            return Err(GrammarError::new("grammar has no valid start rule"));
        }
        for (idx, prods) in rules.iter().enumerate() {
            for prod in prods {
                for sym in prod {
                    match sym {
                        Symbol::Ref(target) if (*target as usize) >= count => {
                            return Err(GrammarError::new(format!(
                                "grammar rule {idx} references undefined rule {target}"
                            )));
                        }
                        Symbol::Byte(set) if set.is_empty() => {
                            return Err(GrammarError::new(format!(
                                "grammar rule {idx} contains an empty byte class"
                            )));
                        }
                        Symbol::Literal(bytes) if bytes.is_empty() => {
                            return Err(GrammarError::new(format!(
                                "grammar rule {idx} contains an empty literal"
                            )));
                        }
                        _ => {}
                    }
                }
            }
        }

        let productive = compute_productive(&rules);
        if !productive[start as usize] {
            return Err(GrammarError::new(
                "grammar defines an empty language with no valid strings",
            ));
        }

        // Prune unproductive productions so every live Earley item has a valid derivation to EOF.
        let pruned_rules: Vec<Vec<Production>> = rules
            .into_iter()
            .map(|prods| {
                prods
                    .into_iter()
                    .filter(|prod| {
                        prod.iter().all(|sym| match sym {
                            Symbol::Ref(r) => productive[*r as usize],
                            Symbol::Byte(set) => !set.is_empty(),
                            Symbol::Literal(bytes) => !bytes.is_empty(),
                        })
                    })
                    .collect()
            })
            .collect();
        let nullable = compute_nullable(&pruned_rules);
        Ok(Self {
            rules: pruned_rules,
            start,
            nullable,
        })
    }

    /// Rule table indexed by [`RuleId`].
    #[inline]
    pub fn rules(&self) -> &[Vec<Production>] {
        &self.rules
    }

    /// Start rule identifier.
    #[inline]
    pub fn start(&self) -> RuleId {
        self.start
    }

    /// Whether `rule` derives the empty string (`ε`).
    #[inline]
    pub fn is_nullable(&self, rule: RuleId) -> bool {
        self.nullable.get(rule as usize).copied().unwrap_or(false)
    }

    /// Wraps this grammar with the model's reasoning delimiters `(open, close)` when reasoning is
    /// enabled:
    ///
    /// - If `starts_in_reasoning` is true (the prompt opened `open`), allows arbitrary reasoning
    ///   bytes until `close`, optional ASCII whitespace, then `self`.
    /// - If `starts_in_reasoning` is false, allows either `self` directly or `open`, arbitrary
    ///   reasoning bytes until `close`, optional ASCII whitespace, then `self`.
    pub fn with_reasoning_prefix(
        self,
        open: &str,
        close: &str,
        starts_in_reasoning: bool,
    ) -> Result<Self, GrammarError> {
        let mut builder = GrammarBuilder::from_grammar(self);
        let target = builder.start;
        let until_close = builder.bytes_until(close.as_bytes());
        let opt_ws = builder.ascii_ws_star();

        let new_start = if starts_in_reasoning {
            builder.add_rule(vec![vec![
                Symbol::Ref(until_close),
                Symbol::Ref(opt_ws),
                Symbol::Ref(target),
            ]])
        } else {
            let mut with_think = Vec::new();
            if !open.is_empty() {
                with_think.push(Symbol::Literal(open.as_bytes().to_vec()));
            }
            with_think.push(Symbol::Ref(until_close));
            with_think.push(Symbol::Ref(opt_ws));
            with_think.push(Symbol::Ref(target));
            builder.add_rule(vec![vec![Symbol::Ref(target)], with_think])
        };
        builder.build(new_start)
    }
}

/// Mutable builder shared by all grammar compilers (`json_schema`, `regex`, `tools`).
pub(crate) struct GrammarBuilder {
    rules: Vec<Vec<Production>>,
    start: RuleId,
    /// Memoized helper rules by symbolic key to keep compiled grammars small.
    cache: BTreeMap<String, RuleId>,
}

impl GrammarBuilder {
    pub(crate) fn new() -> Self {
        Self {
            rules: Vec::new(),
            start: 0,
            cache: BTreeMap::new(),
        }
    }

    pub(crate) fn from_grammar(grammar: Grammar) -> Self {
        Self {
            rules: grammar.rules,
            start: grammar.start,
            cache: BTreeMap::new(),
        }
    }

    /// Reserves an empty rule slot so recursive rules can reference their own [`RuleId`] before
    /// their productions are populated.
    pub(crate) fn reserve_rule(&mut self) -> RuleId {
        let id = u32::try_from(self.rules.len()).unwrap_or(u32::MAX);
        self.rules.push(Vec::new());
        id
    }

    /// Sets the productions of a previously reserved rule.
    pub(crate) fn set_rule(&mut self, id: RuleId, productions: Vec<Production>) {
        self.rules[id as usize] = productions;
    }

    /// Appends a new rule with `productions`.
    pub(crate) fn add_rule(&mut self, productions: Vec<Production>) -> RuleId {
        let id = self.reserve_rule();
        self.set_rule(id, productions);
        id
    }

    /// Returns a cached rule by `key`, building it with `make` if absent.
    pub(crate) fn cached(
        &mut self,
        key: &str,
        make: impl FnOnce(&mut Self) -> Vec<Production>,
    ) -> RuleId {
        if let Some(&id) = self.cache.get(key) {
            return id;
        }
        let id = self.reserve_rule();
        self.cache.insert(key.to_owned(), id);
        let prods = make(self);
        self.set_rule(id, prods);
        id
    }

    /// Builds a validated [`Grammar`] rooted at `start`.
    pub(crate) fn build(self, start: RuleId) -> Result<Grammar, GrammarError> {
        Grammar::new(self.rules, start)
    }

    /// Rule matching zero or more ASCII whitespace bytes (` `, `\t`, `\r`, `\n`).
    pub(crate) fn ascii_ws_star(&mut self) -> RuleId {
        self.cached("ascii_ws_star", |b| {
            let self_id = b.cache["ascii_ws_star"];
            let ws = ByteSet::from_bytes(*b" \t\r\n");
            vec![vec![], vec![Symbol::Byte(ws), Symbol::Ref(self_id)]]
        })
    }

    /// Rule matching any UTF-8 scalar value (1 to 4 bytes).
    pub(crate) fn utf8_char(&mut self) -> RuleId {
        self.cached("utf8_char", |_| {
            let cont = ByteSet::range(0x80, 0xBF);
            vec![
                vec![Symbol::Byte(ByteSet::range(0x00, 0x7F))],
                vec![Symbol::Byte(ByteSet::range(0xC2, 0xDF)), Symbol::Byte(cont)],
                vec![
                    Symbol::Byte(ByteSet::single(0xE0)),
                    Symbol::Byte(ByteSet::range(0xA0, 0xBF)),
                    Symbol::Byte(cont),
                ],
                vec![
                    Symbol::Byte(ByteSet::range(0xE1, 0xEC)),
                    Symbol::Byte(cont),
                    Symbol::Byte(cont),
                ],
                vec![
                    Symbol::Byte(ByteSet::single(0xED)),
                    Symbol::Byte(ByteSet::range(0x80, 0x9F)),
                    Symbol::Byte(cont),
                ],
                vec![
                    Symbol::Byte(ByteSet::range(0xEE, 0xEF)),
                    Symbol::Byte(cont),
                    Symbol::Byte(cont),
                ],
                vec![
                    Symbol::Byte(ByteSet::single(0xF0)),
                    Symbol::Byte(ByteSet::range(0x90, 0xBF)),
                    Symbol::Byte(cont),
                    Symbol::Byte(cont),
                ],
                vec![
                    Symbol::Byte(ByteSet::range(0xF1, 0xF3)),
                    Symbol::Byte(cont),
                    Symbol::Byte(cont),
                    Symbol::Byte(cont),
                ],
                vec![
                    Symbol::Byte(ByteSet::single(0xF4)),
                    Symbol::Byte(ByteSet::range(0x80, 0x8F)),
                    Symbol::Byte(cont),
                    Symbol::Byte(cont),
                ],
            ]
        })
    }

    /// Rule matching any byte sequence up to and INCLUDING the first occurrence of `delimiter`.
    ///
    /// Compiled via a KMP failure-function DFA over `delimiter` so it never backtracks and accepts
    /// arbitrary UTF-8 (including partial prefixes of `delimiter`) until the exact delimiter fires.
    pub(crate) fn bytes_until(&mut self, delimiter: &[u8]) -> RuleId {
        if delimiter.is_empty() {
            return self.add_rule(vec![vec![]]);
        }
        let m = delimiter.len();
        let states: Vec<RuleId> = (0..m).map(|_| self.reserve_rule()).collect();

        // Build KMP prefix function pi[0..m].
        let mut pi = vec![0usize; m];
        for i in 1..m {
            let mut j = pi[i - 1];
            while j > 0 && delimiter[i] != delimiter[j] {
                j = pi[j - 1];
            }
            if delimiter[i] == delimiter[j] {
                j += 1;
            }
            pi[i] = j;
        }

        for s in 0..m {
            // Group outgoing bytes by target state (0..=m, where m means matched & accept).
            let mut by_target: BTreeMap<usize, ByteSet> = BTreeMap::new();
            for byte in 0u8..=255 {
                let mut next = s;
                while next > 0 && delimiter[next] != byte {
                    next = pi[next - 1];
                }
                if delimiter[next] == byte {
                    next += 1;
                }
                by_target.entry(next).or_default().insert(byte);
            }
            let mut prods = Vec::with_capacity(by_target.len());
            for (target, bytes) in by_target {
                if target == m {
                    prods.push(vec![Symbol::Byte(bytes)]);
                } else {
                    prods.push(vec![Symbol::Byte(bytes), Symbol::Ref(states[target])]);
                }
            }
            self.set_rule(states[s], prods);
        }
        states[0]
    }
}

/// Fixed-point nullability analysis: `nullable[r]` iff rule `r` can derive `ε`.
fn compute_nullable(rules: &[Vec<Production>]) -> Vec<bool> {
    let mut nullable = vec![false; rules.len()];
    loop {
        let mut changed = false;
        for (idx, prods) in rules.iter().enumerate() {
            if nullable[idx] {
                continue;
            }
            let can_null = prods.iter().any(|prod| {
                prod.iter().all(|sym| match sym {
                    Symbol::Ref(r) => nullable[*r as usize],
                    Symbol::Byte(_) | Symbol::Literal(_) => false,
                })
            });
            if can_null {
                nullable[idx] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    nullable
}

/// Fixed-point productivity analysis: `productive[r]` iff rule `r` derives at least one finite
/// terminal string.
fn compute_productive(rules: &[Vec<Production>]) -> Vec<bool> {
    let mut productive = vec![false; rules.len()];
    loop {
        let mut changed = false;
        for (idx, prods) in rules.iter().enumerate() {
            if productive[idx] {
                continue;
            }
            let can_produce = prods.iter().any(|prod| {
                prod.iter().all(|sym| match sym {
                    Symbol::Ref(r) => productive[*r as usize],
                    Symbol::Byte(set) => !set.is_empty(),
                    Symbol::Literal(bytes) => !bytes.is_empty(),
                })
            });
            if can_produce {
                productive[idx] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    productive
}
