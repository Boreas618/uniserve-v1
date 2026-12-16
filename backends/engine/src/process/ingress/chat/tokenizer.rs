//! The checkpoint's Hugging Face tokenizer as the chat engine encodes and decodes with it, with
//! the tokens `tokenizer_config.json` declares beside `tokenizer.json` registered on it.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;

use indexmap::IndexMap;
use serde::Deserialize;
use tokenizers::{AddedToken, Model as _, Tokenizer};

/// Loaded Hugging Face tokenizer.
pub(super) struct LoadedTokenizer {
    inner: Tokenizer,
    /// `inner` with its special tokens left unmatched (`encode_special_tokens`), which tokenizes
    /// ordinary text ([`PromptItem::Text`](hlse::processor::PromptItem::Text)): the text of a special
    /// token in it is text, while the added tokens that are not special still match, as a
    /// SentencePiece model's user-defined pieces do. Made at the first ordinary text, so a deployment whose processor states none
    /// holds one tokenizer.
    plain: OnceLock<Tokenizer>,
    /// The identifiers a decode that skips special tokens drops: every identifier whose token
    /// is the text of a special token, as `tokenizers` decides it by the token's text.
    specials: HashSet<u32>,
}

impl LoadedTokenizer {
    /// Loads `tokenizer.json` from `checkpoint_dir` and merges any tokens declared in
    /// `tokenizer_config.json` that are not already present in the definition.
    pub(super) fn load(
        checkpoint_dir: &Path,
        tokenizer_config_text: Option<&str>,
    ) -> Result<Self, String> {
        let path = checkpoint_dir.join("tokenizer.json");
        let mut inner = Tokenizer::from_file(&path)
            .map_err(|err| format!("loading {}: {err}", path.display()))?;

        if let Some(text) = tokenizer_config_text {
            match serde_json::from_str::<DeclaredTokens>(text) {
                Ok(declared) => register_declared_tokens(&mut inner, declared),
                Err(error) => {
                    tracing::warn!(
                        path = %checkpoint_dir.join("tokenizer_config.json").display(),
                        %error,
                        "failed to parse tokenizer_config.json; proceeding with tokenizer.json only"
                    );
                }
            }
        }

        Ok(Self::of(inner))
    }

    /// The tokenizer `inner`, with the identifiers of its special tokens.
    fn of(inner: Tokenizer) -> Self {
        let specials = inner
            .get_added_tokens_decoder()
            .into_values()
            .filter(|token| token.special)
            .flat_map(|token| Self::named(&inner, &token.content))
            .collect();
        Self {
            inner,
            plain: OnceLock::new(),
            specials,
        }
    }

    /// Every identifier whose token is `text`: the added token's and the model vocabulary's,
    /// which a vocabulary may state apart.
    fn named(inner: &Tokenizer, text: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = [inner.token_to_id(text), inner.get_model().token_to_id(text)]
            .into_iter()
            .flatten()
            .collect();
        ids.dedup();
        ids
    }

    /// The identifiers a decode keeps for `text`, a delimiter a processor parses
    /// (`Processor::delimiters`), where the request skips special tokens: those of the special
    /// token `text` is, and none for a text that is no special token, which decodes whatever the
    /// request asks.
    pub(super) fn delimiter(&self, text: &str) -> Vec<u32> {
        if self.inner.get_added_vocabulary().is_special_token(text) {
            Self::named(&self.inner, text)
        } else {
            Vec::new()
        }
    }

    pub(super) fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, String> {
        self.inner
            .encode(text, add_special_tokens)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|err| format!("tokenizer encoding failed: {err}"))
    }

    /// The identifiers of the ordinary text `text`, tokenized without matching special tokens
    /// and without the tokenizer's added beginning or end.
    pub(super) fn encode_text(&self, text: &str) -> Result<Vec<u32>, String> {
        let plain = self.plain.get_or_init(|| {
            let mut plain = self.inner.clone();
            plain.set_encode_special_tokens(true);
            plain
        });
        plain
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|err| format!("tokenizer encoding failed: {err}"))
    }

    /// The identifier of the special token whose text is `text`; `None` when `text` is no special
    /// token of the tokenizer.
    pub(super) fn special(&self, text: &str) -> Option<u32> {
        self.inner
            .get_added_vocabulary()
            .is_special_token(text)
            .then(|| self.inner.token_to_id(text))
            .flatten()
    }

    /// The text of `ids`. A decode that skips special tokens still keeps `kept`, identifiers of
    /// special tokens a processor parses as delimiters ([`Self::delimiter`]): the other special
    /// tokens are taken out before the rest decodes with every token, which is the skipping
    /// decode itself where nothing is kept, since `tokenizers` drops special tokens before its
    /// decoder joins the rest.
    pub(super) fn decode(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
        kept: &[u32],
    ) -> Result<String, String> {
        let decoded = if skip_special_tokens && !kept.is_empty() {
            // Fast path: when none of the slice's tokens are filtered-out special
            // tokens (the overwhelming streaming decode case), pass `ids` directly without
            // heap-allocating a filtered `Vec<u32>`.
            let drops_any = ids
                .iter()
                .any(|id| !kept.contains(id) && self.specials.contains(id));
            if drops_any {
                let filtered: Vec<u32> = ids
                    .iter()
                    .copied()
                    .filter(|id| kept.contains(id) || !self.specials.contains(id))
                    .collect();
                self.inner.decode(&filtered, false)
            } else {
                self.inner.decode(ids, false)
            }
        } else {
            self.inner.decode(ids, skip_special_tokens)
        };
        decoded.map_err(|err| format!("tokenizer decoding failed: {err}"))
    }

    #[cfg(test)]
    pub(super) fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// The largest identifier the vocabulary, added tokens included, names a token by.
    pub(super) fn max_token_id(&self) -> Option<u32> {
        self.inner.get_vocab(true).into_values().max()
    }

    /// Builds a [`crate::grammar::VocabIndex`] byte trie over this tokenizer's vocabulary for
    /// constrained decoding, exposing normal tokens and `kept_delimiters` while excluding
    /// non-delimiter special tokens and registering `eos_token_ids` as grammar terminators.
    ///
    /// When `kept_delimiters` is empty, well-known chat structural delimiter tokens (`<think>`,
    /// `</think>`, `<tool_call>`, `</tool_call>`, `<ctrl3>`, `<ctrl4>`, `<｜DSML｜...`) are still
    /// kept so reasoning-prefixed and tool-call grammars work without a processor roundtrip.
    pub(super) fn vocab_index(
        &self,
        eos_token_ids: &[u32],
        kept_delimiters: &[u32],
    ) -> crate::grammar::VocabIndex {
        let vocab_size = self
            .max_token_id()
            .map_or(0, |max| max.saturating_add(1) as usize);
        let added = self.inner.get_added_tokens_decoder();
        let mut pieces = vec![Vec::new(); vocab_size];
        for (id_usize, slot) in pieces.iter_mut().enumerate() {
            let id = id_usize as u32;
            if let Some(tok) = added.get(&id) {
                let keep_special = !tok.special
                    || kept_delimiters.contains(&id)
                    || (kept_delimiters.is_empty() && is_chat_structural_delimiter(&tok.content));
                if keep_special {
                    *slot = tok.content.as_bytes().to_vec();
                }
                continue;
            }
            if self.specials.contains(&id) && !kept_delimiters.contains(&id) {
                continue;
            }
            if let Some(raw) = decode_vocab_token_bytes(&self.inner, id) {
                *slot = raw;
            }
        }
        crate::grammar::VocabIndex::new(pieces, eos_token_ids.to_vec())
    }
}

/// Loads `tokenizer.json` (+ optional `tokenizer_config.json`) from `checkpoint_dir` and builds a
/// [`crate::grammar::VocabIndex`] for scheduler-side constrained decoding; returns `None` when the
/// checkpoint has no readable tokenizer.
pub(crate) fn load_vocab_index(
    checkpoint_dir: &Path,
    eos_token_ids: &[u32],
) -> Option<crate::grammar::VocabIndex> {
    let config_text = std::fs::read_to_string(checkpoint_dir.join("tokenizer_config.json")).ok();
    let tok = LoadedTokenizer::load(checkpoint_dir, config_text.as_deref()).ok()?;
    Some(tok.vocab_index(eos_token_ids, &[]))
}

fn is_chat_structural_delimiter(content: &str) -> bool {
    matches!(
        content,
        "<think>" | "</think>" | "<tool_call>" | "</tool_call>" | "<ctrl3>" | "<ctrl4>"
    ) || content.starts_with("<｜DSML｜")
        || content.starts_with("</｜DSML｜")
}

/// Recovers the raw UTF-8/byte piece emitted by a single vocabulary token id, handling
/// SentencePiece `<0xXX>` byte fallbacks and GPT-2 byte-level BPE partial UTF-8 pieces.
fn decode_vocab_token_bytes(tokenizer: &Tokenizer, id: u32) -> Option<Vec<u8>> {
    if let Some(raw_piece) = tokenizer.id_to_token(id)
        && let Some(hex) = raw_piece
            .strip_prefix("<0x")
            .and_then(|s| s.strip_suffix('>'))
        && hex.len() == 2
        && let Ok(byte) = u8::from_str_radix(hex, 16)
    {
        return Some(vec![byte]);
    }
    if let Ok(decoded) = tokenizer.decode(&[id], false)
        && !decoded.is_empty()
        && !decoded.contains('\u{FFFD}')
    {
        return Some(decoded.into_bytes());
    }
    let raw_piece = tokenizer.id_to_token(id)?;
    let mut bytes = Vec::with_capacity(raw_piece.len());
    for ch in raw_piece.chars() {
        bytes.push(gpt2_unicode_to_byte(ch)?);
    }
    (!bytes.is_empty()).then_some(bytes)
}

/// Inverse of Hugging Face / GPT-2 byte-level BPE unicode mapping (`bytes_to_unicode`).
fn gpt2_unicode_to_byte(ch: char) -> Option<u8> {
    let cp = ch as u32;
    match cp {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => u8::try_from(cp).ok(),
        0x100..=0x143 => {
            // The 68 shifted control/space bytes in ascending order:
            // 0x00..=0x20 (33), 0x7F..=0xA0 (34), 0xAD (1).
            let idx = cp - 0x100;
            let byte = if idx < 33 {
                idx
            } else if idx < 67 {
                0x7F + (idx - 33)
            } else {
                0xAD
            };
            u8::try_from(byte).ok()
        }
        _ => None,
    }
}

/// Registers tokens declared in `tokenizer_config.json` (`added_tokens_decoder`, named special
/// tokens, `extra_special_tokens`, `additional_special_tokens`) when missing from `tokenizer.json`.
fn register_declared_tokens(tokenizer: &mut Tokenizer, declared: DeclaredTokens) {
    let mut registered: HashSet<String> = tokenizer
        .get_added_tokens_decoder()
        .into_values()
        .map(|tok| tok.content)
        .collect();

    // 1. Register any `added_tokens_decoder` entries in ascending ID order.
    let mut decoder_entries: Vec<(u32, DeclaredToken)> = declared
        .added_tokens_decoder
        .into_iter()
        .filter_map(|(id, tok)| id.parse::<u32>().ok().map(|n| (n, tok)))
        .collect();
    decoder_entries.sort_by_key(|(id, _)| *id);
    for (_, tok) in decoder_entries {
        let added = tok.into_added_token(false);
        if registered.insert(added.content.clone()) {
            if added.special {
                tokenizer.add_special_tokens(&[added]);
            } else {
                tokenizer.add_tokens(&[added]);
            }
        }
    }

    // 2. Register named and extra special tokens in transformers 5.x declaration order.
    let named = [
        declared.bos_token,
        declared.eos_token,
        declared.unk_token,
        declared.sep_token,
        declared.pad_token,
        declared.cls_token,
        declared.mask_token,
    ]
    .into_iter()
    .flatten();
    let (model_specific, listed) = match declared.extra_special_tokens {
        Some(ExtraTokens::Named(table)) => (table.into_values().collect(), Vec::new()),
        Some(ExtraTokens::Listed(list)) => (Vec::new(), list),
        None => (Vec::new(), declared.additional_special_tokens),
    };
    for tok in named
        .chain(model_specific)
        .map(|t| t.into_added_token(true))
        .chain(listed.into_iter().map(|t| t.into_added_token(false)))
    {
        if registered.insert(tok.content.clone()) {
            if tok.special {
                tokenizer.add_special_tokens(&[tok]);
            } else {
                tokenizer.add_tokens(&[tok]);
            }
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct DeclaredTokens {
    added_tokens_decoder: HashMap<String, DeclaredToken>,
    bos_token: Option<DeclaredToken>,
    eos_token: Option<DeclaredToken>,
    unk_token: Option<DeclaredToken>,
    sep_token: Option<DeclaredToken>,
    pad_token: Option<DeclaredToken>,
    cls_token: Option<DeclaredToken>,
    mask_token: Option<DeclaredToken>,
    extra_special_tokens: Option<ExtraTokens>,
    additional_special_tokens: Vec<DeclaredToken>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ExtraTokens {
    Listed(Vec<DeclaredToken>),
    Named(IndexMap<String, DeclaredToken>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum DeclaredToken {
    Text(String),
    Token {
        content: String,
        #[serde(default)]
        single_word: bool,
        #[serde(default)]
        lstrip: bool,
        #[serde(default)]
        rstrip: bool,
        normalized: Option<bool>,
        special: Option<bool>,
    },
}

impl DeclaredToken {
    fn into_added_token(self, force_special: bool) -> AddedToken {
        match self {
            Self::Text(content) => AddedToken::from(content, true),
            Self::Token {
                content,
                single_word,
                lstrip,
                rstrip,
                normalized,
                special,
            } => {
                let special = force_special || special.unwrap_or(false);
                AddedToken::from(content, special)
                    .single_word(single_word)
                    .lstrip(lstrip)
                    .rstrip(rstrip)
                    .normalized(normalized.unwrap_or(!special))
            }
        }
    }
}
