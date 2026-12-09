//! Log-probability policies, token naming, and compact candidate storage carried in sessions.

use hlse::handler::Logprob;
use proto::request::TokenLogprob;
use serde::{Deserialize, Serialize};

use super::super::ChatEngine;

/// Compact wire-serializable candidate logprob entry stored inside a formatting session.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(in super::super) struct StoredLogprob {
    pub(super) token_id: u32,
    pub(super) logprob: f32,
    pub(super) rank: u32,
}

impl From<&TokenLogprob> for StoredLogprob {
    fn from(entry: &TokenLogprob) -> Self {
        Self {
            token_id: entry.token_id,
            logprob: entry.logprob,
            rank: entry.rank,
        }
    }
}

impl From<&StoredLogprob> for TokenLogprob {
    fn from(entry: &StoredLogprob) -> Self {
        Self {
            token_id: entry.token_id,
            logprob: entry.logprob,
            rank: entry.rank,
        }
    }
}

/// How listed tokens (in logprob maps and echoed prompts) are named.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in super::super) enum TokenNaming {
    /// Decoded individually as literal token text (`skip_special_tokens = false`).
    Text,
    /// Named by identifier as `token_id:<id>` (`return_tokens_as_token_ids`).
    TokenId,
}

impl TokenNaming {
    pub(super) fn from_by_id(by_id: bool) -> Self {
        if by_id { Self::TokenId } else { Self::Text }
    }

    pub(super) fn is_by_id(self) -> bool {
        matches!(self, Self::TokenId)
    }

    pub(super) fn format_token(self, engine: &ChatEngine, token_id: u32) -> String {
        engine.token_name(token_id, self.is_by_id())
    }

    fn decode_stored_row(self, engine: &ChatEngine, row: &[StoredLogprob]) -> Vec<Logprob> {
        let entries: Vec<TokenLogprob> = row.iter().map(TokenLogprob::from).collect();
        engine.decode_candidates(&entries, self.is_by_id())
    }
}

/// Which log-probability series a choice requested, carrying [`TokenNaming`] only when at least
/// one series is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in super::super) enum LogprobPolicy {
    Disabled,
    Generated(TokenNaming),
    Prompt(TokenNaming),
    Both(TokenNaming),
}

impl LogprobPolicy {
    pub(in super::super) fn new(
        return_logprobs: bool,
        return_prompt_logprobs: bool,
        tokens_by_id: bool,
    ) -> Self {
        let naming = TokenNaming::from_by_id(tokens_by_id);
        match (return_logprobs, return_prompt_logprobs) {
            (false, false) => Self::Disabled,
            (true, false) => Self::Generated(naming),
            (false, true) => Self::Prompt(naming),
            (true, true) => Self::Both(naming),
        }
    }

    pub(in super::super) fn wants_generated(self) -> bool {
        matches!(self, Self::Generated(_) | Self::Both(_))
    }

    pub(in super::super) fn wants_prompt(self) -> bool {
        matches!(self, Self::Prompt(_) | Self::Both(_))
    }

    pub(super) fn tokens_by_id(self) -> bool {
        match self {
            Self::Disabled => false,
            Self::Generated(naming) | Self::Prompt(naming) | Self::Both(naming) => {
                naming.is_by_id()
            }
        }
    }

    fn generated_naming(self) -> Option<TokenNaming> {
        match self {
            Self::Generated(naming) | Self::Both(naming) => Some(naming),
            Self::Disabled | Self::Prompt(_) => None,
        }
    }

    fn prompt_naming(self) -> Option<TokenNaming> {
        match self {
            Self::Prompt(naming) | Self::Both(naming) => Some(naming),
            Self::Disabled | Self::Generated(_) => None,
        }
    }

    /// Fallback single-candidate entry for a sampled token when generated logprobs are requested
    /// before a paired `Event::TokenLogprobs` provides the full top-k candidate list.
    pub(in super::super) fn fallback_entry(
        self,
        token_id: u32,
        logprob: Option<f32>,
    ) -> Option<Vec<StoredLogprob>> {
        self.wants_generated().then(|| {
            logprob.map_or_else(Vec::new, |lp| {
                vec![StoredLogprob {
                    token_id,
                    logprob: lp,
                    rank: 1,
                }]
            })
        })
    }

    /// Decodes echoed prompt token names when generated logprobs are enabled; empty otherwise.
    pub(in super::super) fn echo_tokens(
        self,
        engine: &ChatEngine,
        prompt_ids: &[u32],
    ) -> Vec<String> {
        match self.generated_naming() {
            Some(naming) => prompt_ids
                .iter()
                .map(|&id| naming.format_token(engine, id))
                .collect(),
            None => Vec::new(),
        }
    }

    /// Decodes prompt-position candidate rows when prompt logprobs were requested.
    pub(super) fn decode_prompt(
        self,
        engine: &ChatEngine,
        scores: &[Vec<StoredLogprob>],
    ) -> Option<Vec<Vec<Logprob>>> {
        let naming = self.prompt_naming()?;
        Some(
            scores
                .iter()
                .map(|row| naming.decode_stored_row(engine, row))
                .collect(),
        )
    }

    /// Decodes generated-token candidate rows when generated logprobs were requested.
    pub(super) fn decode_generated(
        self,
        engine: &ChatEngine,
        rows: &[Vec<StoredLogprob>],
    ) -> Option<Vec<Vec<Logprob>>> {
        let naming = self.generated_naming()?;
        Some(
            rows.iter()
                .map(|row| naming.decode_stored_row(engine, row))
                .collect(),
        )
    }
}

impl ChatEngine {
    /// The name a listed token goes by: `token_id:<id>` when the request names tokens by their
    /// identifiers, its text decoded alone otherwise.
    pub(in super::super) fn token_name(&self, token_id: u32, by_id: bool) -> String {
        if by_id {
            format!("token_id:{token_id}")
        } else {
            self.decode_single_token(token_id)
        }
    }

    fn decode_single_token(&self, token_id: u32) -> String {
        if let Some(tokenizer) = &self.tokenizer {
            // Decode each logprob candidate individually with `skip_special_tokens = false` so
            // special tokens keep their literal representation and never collide as empty keys.
            tokenizer
                .decode(&[token_id], false, &[])
                .unwrap_or_else(|_| format!("token_id:{token_id}"))
        } else {
            u8::try_from(token_id)
                .map(|b| String::from_utf8_lossy(&[b]).into_owned())
                .unwrap_or_else(|_| format!("token_id:{token_id}"))
        }
    }

    pub(in super::super) fn decode_candidates(
        &self,
        entries: &[TokenLogprob],
        by_id: bool,
    ) -> Vec<Logprob> {
        entries
            .iter()
            .map(|entry| Logprob {
                token_id: entry.token_id,
                token: self.token_name(entry.token_id, by_id),
                logprob: entry.logprob,
                rank: entry.rank,
            })
            .collect()
    }
}

/// The characters (Unicode scalar values) of `names`, as vLLM's `text_offset` counts a token's
/// text (Python's `len`).
pub(in super::super) fn chars(names: &[String]) -> u32 {
    let count: usize = names.iter().map(|name| name.chars().count()).sum();
    u32::try_from(count).unwrap_or(u32::MAX)
}
