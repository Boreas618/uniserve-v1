//! Special-token decoding policy and O(1) rolling BPE streaming decode window.

use serde::{Deserialize, Serialize};

use super::super::ChatEngine;

/// Trailing context tokens retained behind the incremental streaming decode cursor so BPE
/// spacing/byte-level merges decode identically to a full decode while keeping session size O(1).
const CONTEXT_TOKENS: usize = 6;

/// Maximum trailing lookback for incomplete multi-byte UTF-8 sequences so streaming decode stays
/// O(1) even if a model emits consecutive invalid UTF-8 byte tokens.
const MAX_UTF8_LOOKBACK: usize = 8;

/// Special-token filtering policy applied when detokenizing a choice's generated tokens.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in super::super) enum SpecialTokens {
    /// Keep every special token in decoded text (`skip_special_tokens == false`).
    KeepAll,
    /// Skip special tokens except the processor-declared delimiter IDs needed for parsing
    /// (`skip_special_tokens == true`).
    SkipExcept {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        delimiters: Vec<u32>,
    },
}

impl SpecialTokens {
    pub(super) fn from_lowered(skip_special_tokens: bool, delimiters: &[u32]) -> Self {
        if skip_special_tokens {
            Self::SkipExcept {
                delimiters: delimiters.to_vec(),
            }
        } else {
            Self::KeepAll
        }
    }

    /// Decodes `tokens` under this special-token policy.
    pub(super) fn decode(&self, engine: &ChatEngine, tokens: &[u32]) -> String {
        let (skip, kept) = self.as_decode_args();
        engine.decode_tokens(tokens, skip, kept)
    }

    /// Decodes `tokens` into the prefix safe to emit during streaming, holding back trailing
    /// U+FFFD (incomplete multi-byte UTF-8) until `finished`.
    pub(super) fn decode_safe(
        &self,
        engine: &ChatEngine,
        tokens: &[u32],
        finished: bool,
    ) -> String {
        let mut text = self.decode(engine, tokens);
        if !finished {
            while text.ends_with('\u{FFFD}') {
                text.pop();
            }
        }
        text
    }

    pub(super) fn as_decode_args(&self) -> (bool, &[u32]) {
        match self {
            Self::KeepAll => (false, &[]),
            Self::SkipExcept { delimiters } => (true, delimiters.as_slice()),
        }
    }
}

/// Outcome of advancing a [`StreamingWindow`] across newly generated tokens.
#[derive(Debug, PartialEq, Eq)]
pub(in super::super) enum DecodeStep {
    /// No newly complete text was produced (no new tokens, or trailing incomplete UTF-8 held back).
    Unchanged,
    /// Newly decoded text delta; the rolling window has been compacted to at most
    /// `CONTEXT_TOKENS` decoded context tokens.
    Delta(String),
    /// Tokenizer rewrote characters across the context boundary before any prefix trimming;
    /// carries the full safe decoded text from token 0 so the formatter can re-diff cleanly.
    ResyncFull(String),
}

/// Bounded O(1) rolling token window for incremental streaming detokenization.
///
/// Invariant: `decoded_in_window <= tokens.len()`. Each [`Self::advance`] that emits a delta
/// drains decoded tokens older than `CONTEXT_TOKENS` into `trimmed_tokens`, keeping the serialized
/// session O(1) across arbitrarily long streams.
#[derive(Debug, Default, Serialize, Deserialize)]
pub(in super::super) struct StreamingWindow {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tokens: Vec<u32>,
    #[serde(default)]
    trimmed_tokens: usize,
    #[serde(default)]
    decoded_in_window: usize,
}

impl StreamingWindow {
    pub(in super::super) fn push(&mut self, token: u32) {
        self.tokens.push(token);
    }

    /// Total number of tokens generated so far, including any leading prefix compacted away.
    pub(in super::super) fn total_tokens(&self) -> usize {
        self.trimmed_tokens.saturating_add(self.tokens.len())
    }

    /// Incrementally decodes newly appended tokens using a bounded BPE prefix context window,
    /// holding back incomplete trailing UTF-8 sequences until `finished`.
    pub(in super::super) fn advance(
        &mut self,
        engine: &ChatEngine,
        special: &SpecialTokens,
        finished: bool,
    ) -> DecodeStep {
        let prev_len = self.decoded_in_window.min(self.tokens.len());
        let total_len = self.tokens.len();
        if total_len <= prev_len {
            return DecodeStep::Unchanged;
        }

        let read_start = prev_len.saturating_sub(CONTEXT_TOKENS);
        let prev_ctx = if prev_len > read_start {
            special.decode(engine, &self.tokens[read_start..prev_len])
        } else {
            String::new()
        };

        // Find the furthest token boundary `target_len` in `min_target..=total_len` whose decoded
        // text does not end in an incomplete UTF-8 replacement char (`!finished`).
        let min_target = total_len.saturating_sub(MAX_UTF8_LOOKBACK).max(prev_len);
        let mut target_len = total_len;
        let mut full_ctx = special.decode(engine, &self.tokens[read_start..target_len]);
        if !finished {
            while target_len > min_target && full_ctx.ends_with('\u{FFFD}') {
                target_len -= 1;
                if target_len == prev_len {
                    full_ctx = prev_ctx.clone();
                    break;
                }
                full_ctx = special.decode(engine, &self.tokens[read_start..target_len]);
            }
            if full_ctx.ends_with('\u{FFFD}') && target_len == min_target && min_target > prev_len {
                target_len = prev_len;
                full_ctx = prev_ctx.clone();
            }
        }

        if target_len <= prev_len {
            return DecodeStep::Unchanged;
        }

        match full_ctx.strip_prefix(&prev_ctx) {
            Some(delta) => {
                let delta = delta.to_owned();
                self.compact_to(target_len);
                DecodeStep::Delta(delta)
            }
            None if self.trimmed_tokens == 0 => {
                // Tokenizer rewrote characters across the context boundary before any prefix
                // trimming: fall back to full decode and resync the decode cursor.
                let safe = special.decode_safe(engine, &self.tokens, finished);
                self.decoded_in_window = target_len;
                DecodeStep::ResyncFull(safe)
            }
            None => {
                // Prefix tokens older than the rolling window were already emitted; decode the
                // newly ready slice directly as fallback.
                let delta = special.decode(engine, &self.tokens[prev_len..target_len]);
                self.compact_to(target_len);
                DecodeStep::Delta(delta)
            }
        }
    }

    fn compact_to(&mut self, target_len: usize) {
        let drop_count = target_len.saturating_sub(CONTEXT_TOKENS);
        if drop_count > 0 {
            self.tokens.drain(..drop_count);
            self.trimmed_tokens = self.trimmed_tokens.saturating_add(drop_count);
        }
        self.decoded_in_window = target_len.saturating_sub(drop_count);
    }

    #[cfg(test)]
    pub(in super::super) fn window_len(&self) -> usize {
        self.tokens.len()
    }

    #[cfg(test)]
    pub(in super::super) fn trimmed_tokens(&self) -> usize {
        self.trimmed_tokens
    }
}
