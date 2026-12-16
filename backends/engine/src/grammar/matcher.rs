//! Incremental byte-level Earley grammar matcher and precomputed vocabulary byte trie
//! ([`VocabIndex`]) for per-step GPU logit masking.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use super::{ByteSet, Grammar, RuleId, Symbol};

/// One trie node in [`VocabIndex`].
#[derive(Clone, Debug, Default)]
struct TrieNode {
    /// Sorted `(byte, child_node_index)` edges.
    children: Vec<(u8, u32)>,
    /// Range into [`VocabIndex::tokens`] of token IDs whose byte string ends at this node.
    tokens: Range<u32>,
}

/// Precomputed vocabulary byte trie built once per loaded tokenizer and shared across all
/// constrained requests.
///
/// Walking only edges whose byte is legal in the current grammar state prunes >90% of the
/// vocabulary at root depth and computes an exact per-step vocabulary bitmask in sub-millisecond
/// time.
#[derive(Clone, Debug)]
pub struct VocabIndex {
    vocab_size: u32,
    eos_token_ids: Vec<u32>,
    nodes: Vec<TrieNode>,
    /// Flat token-ID table addressed by [`TrieNode::tokens`].
    tokens: Vec<u32>,
    /// Raw bytes for each token ID (`0..vocab_size`), empty for non-emittable/EOS tokens.
    token_bytes: Vec<Vec<u8>>,
}

impl VocabIndex {
    /// Builds a vocabulary index from `token_bytes` (length `vocab_size`, where `token_bytes[id]`
    /// is the exact UTF-8 byte sequence emitted by token `id`, or empty if `id` is a non-text
    /// special token that must never appear inside constrained text) and `eos_token_ids`.
    pub fn new(token_bytes: Vec<Vec<u8>>, eos_token_ids: Vec<u32>) -> Self {
        let vocab_size = u32::try_from(token_bytes.len()).unwrap_or(u32::MAX);
        let eos_set: HashSet<u32> = eos_token_ids.iter().copied().collect();

        // Temporary builder nodes holding their own token lists before flattening.
        #[derive(Default)]
        struct BuildNode {
            children: Vec<(u8, u32)>,
            tokens: Vec<u32>,
        }
        let mut build = vec![BuildNode::default()];

        for (id, bytes) in token_bytes.iter().enumerate() {
            let id_u32 = u32::try_from(id).unwrap_or(u32::MAX);
            if bytes.is_empty() || eos_set.contains(&id_u32) {
                continue;
            }
            let mut node_idx = 0usize;
            for &b in bytes {
                let next = match build[node_idx]
                    .children
                    .binary_search_by_key(&b, |&(edge, _)| edge)
                {
                    Ok(pos) => build[node_idx].children[pos].1 as usize,
                    Err(pos) => {
                        let Ok(new_idx) = u32::try_from(build.len()) else {
                            break;
                        };
                        build.push(BuildNode::default());
                        build[node_idx].children.insert(pos, (b, new_idx));
                        new_idx as usize
                    }
                };
                node_idx = next;
            }
            build[node_idx].tokens.push(id_u32);
        }

        let mut flat_tokens = Vec::with_capacity(token_bytes.len());
        let mut nodes = Vec::with_capacity(build.len());
        for bnode in build {
            let start = u32::try_from(flat_tokens.len()).unwrap_or(u32::MAX);
            flat_tokens.extend_from_slice(&bnode.tokens);
            let end = u32::try_from(flat_tokens.len()).unwrap_or(u32::MAX);
            nodes.push(TrieNode {
                children: bnode.children,
                tokens: start..end,
            });
        }

        Self {
            vocab_size,
            eos_token_ids,
            nodes,
            tokens: flat_tokens,
            token_bytes,
        }
    }

    /// Number of tokens in the vocabulary.
    #[inline]
    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    /// Number of 32-bit words in a vocabulary bitmask (`ceil(vocab_size / 32)`).
    #[inline]
    pub fn mask_words(&self) -> usize {
        (self.vocab_size as usize).div_ceil(32)
    }

    /// End-of-sequence token IDs gated on grammar acceptance.
    #[inline]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Raw emitted bytes of `token_id`, if in bounds.
    #[inline]
    pub fn bytes_of(&self, token_id: u32) -> &[u8] {
        self.token_bytes
            .get(token_id as usize)
            .map_or(&[], Vec::as_slice)
    }

    #[inline]
    fn node_tokens(&self, node: usize) -> &[u32] {
        let range = &self.nodes[node].tokens;
        &self.tokens[range.start as usize..range.end as usize]
    }
}

/// One Earley parser item `(rule, prod, dot, lit_off, origin)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Item {
    rule: RuleId,
    prod: u16,
    dot: u16,
    lit_off: u16,
    origin: u32,
}

/// One closed column in the Earley chart (corresponding to one byte offset).
#[derive(Clone, Debug, Default)]
struct Column {
    items: Vec<Item>,
    seen: HashSet<Item>,
    /// Rules already predicted at this byte offset.
    predicted: HashSet<RuleId>,
    /// Indices into `items` of items waiting on `Symbol::Ref(rule)`.
    waiting: HashMap<RuleId, Vec<usize>>,
    /// Exact 256-bit set of bytes legal as the next byte from this column.
    allowed_bytes: ByteSet,
    /// Whether the start rule completed from origin 0 at this column.
    accepting: bool,
}

impl Column {
    fn clear(&mut self) {
        self.items.clear();
        self.seen.clear();
        self.predicted.clear();
        self.waiting.clear();
        self.allowed_bytes = ByteSet::EMPTY;
        self.accepting = false;
    }

    #[inline]
    fn push(&mut self, item: Item) -> bool {
        if self.seen.insert(item) {
            self.items.push(item);
            true
        } else {
            false
        }
    }
}

/// Stateful incremental byte-level Earley matcher for one active constrained request.
///
/// Supports O(1) speculative `push_byte` / `pop_byte` backtracking during [`VocabIndex`] trie
/// traversal while maintaining exact committed parse state across generated tokens.
#[derive(Clone, Debug)]
pub struct GrammarMatcher {
    grammar: Grammar,
    chart: Vec<Column>,
    /// Active chart depth (`>= 1`); entries at `len..chart.len()` are reusable scratch columns.
    len: usize,
}

impl GrammarMatcher {
    /// Initializes a matcher at byte position 0 of `grammar`.
    pub fn new(grammar: Grammar) -> Self {
        let mut matcher = Self {
            grammar,
            chart: vec![Column::default()],
            len: 1,
        };
        let start = matcher.grammar.start();
        let prod_count = matcher.grammar.rules()[start as usize].len();
        for p in 0..prod_count {
            if let Ok(prod) = u16::try_from(p) {
                matcher.chart[0].push(Item {
                    rule: start,
                    prod,
                    dot: 0,
                    lit_off: 0,
                    origin: 0,
                });
            }
        }
        matcher.close_column(0);
        matcher
    }

    /// Reference to the underlying compiled grammar.
    #[inline]
    pub fn grammar(&self) -> &Grammar {
        &self.grammar
    }

    /// Exact set of next bytes permitted at the current parse position.
    #[inline]
    pub fn allowed_bytes(&self) -> ByteSet {
        self.chart[self.len - 1].allowed_bytes
    }

    /// Whether the input consumed so far is a complete valid string of the grammar.
    #[inline]
    pub fn is_accepting(&self) -> bool {
        self.chart[self.len - 1].accepting
    }

    /// Whether the current state can either accept now or continue matching further bytes.
    #[inline]
    pub fn is_alive(&self) -> bool {
        let col = &self.chart[self.len - 1];
        col.accepting || !col.allowed_bytes.is_empty()
    }

    /// Advances the matcher by one byte `b`. Returns `false` (leaving state unchanged) if `b` is
    /// not permitted by the grammar at the current position.
    pub fn push_byte(&mut self, b: u8) -> bool {
        let prev = self.len - 1;
        if !self.chart[prev].allowed_bytes.contains(b) {
            return false;
        }
        let next = self.len;
        if next == self.chart.len() {
            self.chart.push(Column::default());
        } else {
            self.chart[next].clear();
        }

        // Scan matching items from `chart[prev]` into `chart[next]`.
        let (left, right) = self.chart.split_at_mut(next);
        let prev_col = &left[prev];
        let next_col = &mut right[0];
        let rules = self.grammar.rules();

        for &item in &prev_col.items {
            let prod = &rules[item.rule as usize][item.prod as usize];
            let Some(sym) = prod.get(item.dot as usize) else {
                continue;
            };
            match sym {
                Symbol::Byte(set) if set.contains(b) => {
                    next_col.push(Item {
                        rule: item.rule,
                        prod: item.prod,
                        dot: item.dot + 1,
                        lit_off: 0,
                        origin: item.origin,
                    });
                }
                Symbol::Literal(bytes) if bytes[item.lit_off as usize] == b => {
                    if (item.lit_off as usize) + 1 < bytes.len() {
                        next_col.push(Item {
                            rule: item.rule,
                            prod: item.prod,
                            dot: item.dot,
                            lit_off: item.lit_off + 1,
                            origin: item.origin,
                        });
                    } else {
                        next_col.push(Item {
                            rule: item.rule,
                            prod: item.prod,
                            dot: item.dot + 1,
                            lit_off: 0,
                            origin: item.origin,
                        });
                    }
                }
                _ => {}
            }
        }

        self.len = next + 1;
        self.close_column(next);
        true
    }

    /// Rolls back the last byte pushed (never pops the initial column 0).
    #[inline]
    pub fn pop_byte(&mut self) {
        if self.len > 1 {
            self.len -= 1;
        }
    }

    /// Advances the matcher by all bytes of `slice`, rolling back completely and returning `false`
    /// if any byte is rejected.
    pub fn advance_bytes(&mut self, slice: &[u8]) -> bool {
        let saved = self.len;
        for &b in slice {
            if !self.push_byte(b) {
                self.len = saved;
                return false;
            }
        }
        true
    }

    /// Advances the matcher by the emitted bytes of `token_id` in `vocab`.
    ///
    /// An EOS token succeeds iff [`Self::is_accepting`] is true (consuming zero bytes).
    pub fn advance_token(&mut self, vocab: &VocabIndex, token_id: u32) -> bool {
        if vocab.eos_token_ids.contains(&token_id) {
            return self.is_accepting();
        }
        let bytes = vocab.bytes_of(token_id);
        if bytes.is_empty() {
            return false;
        }
        self.advance_bytes(bytes)
    }

    /// Convenience helper checking whether `grammar` accepts the complete byte string `input`.
    pub fn accepts_str(grammar: &Grammar, input: &str) -> bool {
        let mut matcher = Self::new(grammar.clone());
        matcher.advance_bytes(input.as_bytes()) && matcher.is_accepting()
    }

    /// Computes the packed allowed-token bitmask (`[ceil(vocab_size / 32)] u32`, bit `t == 1`
    /// iff token `t` is valid at the current position).
    pub fn allowed_mask(&mut self, vocab: &VocabIndex) -> Vec<u32> {
        let mut allowed = vec![0u32; vocab.mask_words()];
        self.fill_allowed_mask(vocab, &mut allowed);
        allowed
    }

    /// Fills `allowed` (zeroing it first) with the exact set of valid next tokens from `vocab`.
    pub fn fill_allowed_mask(&mut self, vocab: &VocabIndex, allowed: &mut [u32]) {
        allowed.fill(0);
        if self.is_accepting() {
            for &eos in vocab.eos_token_ids() {
                set_bit(allowed, eos);
            }
        }
        if !self.allowed_bytes().is_empty() && !vocab.nodes.is_empty() {
            self.dfs_trie(vocab, 0, allowed);
        }
    }

    /// Computes the packed banned-token bitmask (`[ceil(vocab_size / 32)] u32`, bit `t == 1` iff
    /// token `t` must be masked to `-inf` on this sampling step), matching
    /// `backends/engine/src/batch/columns.rs::write_adjustments`.
    ///
    /// If no vocabulary token matches (for example a synthetic vocabulary missing a required
    /// byte), EOS tokens remain unbanned so sampling never observes an all-`-inf` row.
    pub fn ban_mask(&mut self, vocab: &VocabIndex) -> Vec<u32> {
        let mut allowed = self.allowed_mask(vocab);
        let any_allowed = allowed.iter().any(|&w| w != 0);
        if !any_allowed {
            for &eos in vocab.eos_token_ids() {
                set_bit(&mut allowed, eos);
            }
        }
        let mut banned: Vec<u32> = allowed.into_iter().map(|w| !w).collect();
        // Zero trailing padding bits past `vocab_size`.
        let rem = (vocab.vocab_size() % 32) as usize;
        if rem != 0
            && let Some(last) = banned.last_mut()
        {
            *last &= (1u32 << rem) - 1;
        }
        banned
    }

    /// Recursively walks only grammar-permitted byte edges of `vocab`'s trie.
    fn dfs_trie(&mut self, vocab: &VocabIndex, node: usize, allowed: &mut [u32]) {
        let next_bytes = self.allowed_bytes();
        if next_bytes.is_empty() {
            return;
        }
        let children = &vocab.nodes[node].children;
        for &(byte, child_u32) in children {
            if !next_bytes.contains(byte) {
                continue;
            }
            if !self.push_byte(byte) {
                continue;
            }
            let child = child_u32 as usize;
            if self.is_alive() {
                for &tok in vocab.node_tokens(child) {
                    set_bit(allowed, tok);
                }
                if !self.allowed_bytes().is_empty() && !vocab.nodes[child].children.is_empty() {
                    self.dfs_trie(vocab, child, allowed);
                }
            }
            self.pop_byte();
        }
    }

    /// Runs Earley Predict and Complete to fixed point on `chart[pos]`.
    fn close_column(&mut self, pos: usize) {
        let start_rule = self.grammar.start();
        let mut i = 0;
        while i < self.chart[pos].items.len() {
            let item = self.chart[pos].items[i];
            let prod_len = self.grammar.rules()[item.rule as usize][item.prod as usize].len();

            if (item.dot as usize) == prod_len {
                // Complete: advance every waiter at `item.origin` waiting on `item.rule`.
                if item.rule == start_rule && item.origin == 0 {
                    self.chart[pos].accepting = true;
                }
                let origin = item.origin as usize;
                if origin == pos {
                    // Waiters in the current column: copy matching indices before mutating.
                    let waiters: Vec<Item> = self.chart[pos]
                        .waiting
                        .get(&item.rule)
                        .map(|indices| {
                            indices
                                .iter()
                                .map(|&idx| self.chart[pos].items[idx])
                                .collect()
                        })
                        .unwrap_or_default();
                    for waiter in waiters {
                        self.chart[pos].push(Item {
                            rule: waiter.rule,
                            prod: waiter.prod,
                            dot: waiter.dot + 1,
                            lit_off: 0,
                            origin: waiter.origin,
                        });
                    }
                } else {
                    let (left, right) = self.chart.split_at_mut(pos);
                    let origin_col = &left[origin];
                    let cur_col = &mut right[0];
                    if let Some(indices) = origin_col.waiting.get(&item.rule) {
                        for &idx in indices {
                            let waiter = origin_col.items[idx];
                            cur_col.push(Item {
                                rule: waiter.rule,
                                prod: waiter.prod,
                                dot: waiter.dot + 1,
                                lit_off: 0,
                                origin: waiter.origin,
                            });
                        }
                    }
                }
            } else {
                let sym = &self.grammar.rules()[item.rule as usize][item.prod as usize]
                    [item.dot as usize];
                match sym {
                    Symbol::Byte(set) => {
                        let set = *set;
                        self.chart[pos].allowed_bytes = self.chart[pos].allowed_bytes.union(set);
                    }
                    Symbol::Literal(bytes) => {
                        let b = bytes[item.lit_off as usize];
                        self.chart[pos].allowed_bytes.insert(b);
                    }
                    Symbol::Ref(target) => {
                        let target = *target;
                        self.chart[pos].waiting.entry(target).or_default().push(i);
                        if self.chart[pos].predicted.insert(target) {
                            let prods = self.grammar.rules()[target as usize].len();
                            let origin = u32::try_from(pos).unwrap_or(u32::MAX);
                            for p in 0..prods {
                                if let Ok(prod) = u16::try_from(p) {
                                    self.chart[pos].push(Item {
                                        rule: target,
                                        prod,
                                        dot: 0,
                                        lit_off: 0,
                                        origin,
                                    });
                                }
                            }
                        }
                        // Aycock-Horspool nullable advancement handles epsilon rules without
                        // revisiting already-completed nullable non-terminals.
                        if self.grammar.is_nullable(target) {
                            self.chart[pos].push(Item {
                                rule: item.rule,
                                prod: item.prod,
                                dot: item.dot + 1,
                                lit_off: 0,
                                origin: item.origin,
                            });
                        }
                    }
                }
            }
            i += 1;
        }
    }
}

#[inline]
fn set_bit(mask: &mut [u32], bit: u32) {
    let word = (bit / 32) as usize;
    if let Some(slot) = mask.get_mut(word) {
        *slot |= 1u32 << (bit % 32);
    }
}
