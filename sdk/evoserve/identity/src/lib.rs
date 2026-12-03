//! The ABI identity of the interface crate (`evoserve::abi::IDENTITY`), which a module carries
//! and a base compares with its own before it runs the module.
//!
//! The interface crate is the module side of the boundary in full: its types and their layouts,
//! the encodings of the standard interfaces' values, the imports it calls and how it packs their
//! arguments, the exports its macros generate and the method numbers they dispatch on. Function
//! bodies define the boundary as much as signatures do (an import's caller packs the arguments
//! the base unpacks, a `#[interface]` proxy encodes what the base decodes), so the identity
//! covers every token the crate compiles from, and two crates whose compiled code could differ
//! never share it. The items of its path dependencies that it reaches (`evoserve-core`'s
//! `decision`, `Access`, `storage::Medium`, and what those reach) compile into every module as
//! well and cross the boundary as the crate's own do, so the identity covers them too, derived
//! from the paths the crate states ([`Dependency`]).
//!
//! What cannot reach compiled code is left out, so an edit of it keeps the identity, and every
//! module built against the crate keeps running on every base built from it:
//!
//! - comments, which the lexer discards, and formatting: whitespace, line breaks and indentation
//!   separate tokens and are no tokens themselves, and the optional trailing comma of a list
//!   (fields, variants, arguments, parameters), which `rustfmt` writes as a list's layout needs;
//! - documentation (`///`, `//!`, `/** */` and `#[doc]`), and the attributes that configure only
//!   lints (`allow`, `expect`, `warn`, `deny`, `forbid`, `must_use`, `clippy::*`) or formatting
//!   (`rustfmt::*`);
//! - items under `#[cfg(test)]`, which only the crate's own tests compile.
//!
//! Each source is reduced to its canonical tokens, written one after another as the lexer would
//! read them back (an identifier, a literal or a group followed by a space, a punctuation
//! character followed by one unless it joins the next, as `->` and `'a` do), and the identity is
//! the SHA-256 of every source's path and canonical tokens, in the order of their paths, followed
//! by each dependency's sources' paths and the canonical tokens of their reached items.

mod dependency;

use std::collections::BTreeSet;
use std::fmt;

use proc_macro2::{Delimiter, Spacing, TokenStream, TokenTree};
use quote::ToTokens;
use sha2::{Digest, Sha256};
use syn::visit_mut::{self, VisitMut};

pub use dependency::Dependency;

/// The first word of an attribute's path that only documents the code or configures lints or
/// formatting, none of which reaches compiled code.
const INERT_ATTRIBUTES: &[&str] = &[
    "doc", "allow", "expect", "warn", "deny", "forbid", "must_use", "clippy", "rustfmt",
];

/// What keeps the identity from being derived: the source or the reference `path` names, and
/// why.
#[derive(Debug)]
pub struct Error {
    pub path: String,
    pub reason: String,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} {}", self.path, self.reason)
    }
}

impl std::error::Error for Error {}

/// The identity of the crate whose Rust sources are `sources`, each as its path in the crate
/// (`/`-separated, the same on every host) and its text, in any order, and of the items of its
/// path `dependencies` it reaches ([`Dependency`]): 64 lowercase hexadecimal digits.
///
/// # Errors
///
/// [`Error`] for the first source, in the order of their paths, that does not parse, and for a
/// dependency's source that does not lex, module that no source holds, or item the crate names
/// and the dependency lacks.
pub fn identity<'a>(
    sources: impl IntoIterator<Item = (&'a str, &'a str)>,
    dependencies: &[Dependency<'a>],
) -> Result<String, Error> {
    let mut sources: Vec<(&str, &str)> = sources.into_iter().collect();
    sources.sort_unstable_by_key(|&(path, _)| path);
    let mut dependencies: Vec<&Dependency<'a>> = dependencies.iter().collect();
    dependencies.sort_unstable_by_key(|dependency| dependency.name);

    let mut hasher = Sha256::new();
    let mut references = vec![BTreeSet::new(); dependencies.len()];
    for (path, text) in sources {
        let stream = canonical(text).map_err(|cause| Error {
            path: path.to_owned(),
            reason: format!("does not parse as Rust: {cause}"),
        })?;
        for (dependency, found) in dependencies.iter().zip(&mut references) {
            dependency::references(stream.clone(), dependency.name, found);
        }

        let mut tokens = String::with_capacity(text.len());
        write_tokens(stream, &mut tokens);
        fold(&mut hasher, path, &tokens);
    }

    // The items each dependency holds that the sources reach fold in after the sources, each
    // source of a dependency under the dependency's name, its reached items in their order.
    for (dependency, found) in dependencies.iter().zip(&references) {
        for (path, tokens) in dependency::reached(dependency, found)? {
            fold(&mut hasher, &format!("{}/{path}", dependency.name), &tokens);
        }
    }

    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// Folds one source into `hasher`: its path and its canonical tokens, each preceded by its
/// length in bytes, so no two sequences of sources run together into the same bytes.
fn fold(hasher: &mut Sha256, path: &str, tokens: &str) {
    hasher.update((path.len() as u64).to_le_bytes());
    hasher.update(path.as_bytes());
    hasher.update((tokens.len() as u64).to_le_bytes());
    hasher.update(tokens.as_bytes());
}

/// The tokens of the Rust file `text` without its test-only items and the optional trailing
/// separators of its lists; [`write_tokens`] leaves out its inert attributes as it writes them.
fn canonical(text: &str) -> syn::Result<TokenStream> {
    let mut file = syn::parse_file(text)?;
    Canonical.visit_file_mut(&mut file);
    Ok(file.into_token_stream())
}

/// Removes from a parsed file what its compiled code does not depend on and its formatting
/// does:
///
/// - the items only a test configuration compiles, at every level items are declared at;
/// - the trailing comma of a list whose last separator is optional, which `rustfmt` writes when
///   it lays the list out one element per line and leaves out when it fits one line, so a
///   comment that lengthens a line adds it: fields, variants, arguments, parameters, generics,
///   `where` predicates, array and slice elements, `use` groups, the comma after a `match` arm
///   that is a block or the last arm, and a tuple's of two elements or more (`(a,)` is a tuple of
///   one and `(a)` none, so that comma stays).
///
/// A list followed by more of its syntax keeps the separator the syntax requires: the fields
/// before a struct's base `..base` or a pattern's rest `..`, and the parameters before a
/// variadic `...`. Macro invocations are left as they are written: their tokens are the macro's
/// input, which no list syntax governs.
struct Canonical;

impl Canonical {
    /// Removes the items of `items` that only a test configuration compiles.
    fn retain_compiled<T: ToTokens>(items: &mut Vec<T>) {
        items.retain(|item| !test_only(item));
    }
}

impl VisitMut for Canonical {
    fn visit_file_mut(&mut self, node: &mut syn::File) {
        Self::retain_compiled(&mut node.items);
        visit_mut::visit_file_mut(self, node);
    }

    fn visit_item_mod_mut(&mut self, node: &mut syn::ItemMod) {
        if let Some((_, items)) = &mut node.content {
            Self::retain_compiled(items);
        }
        visit_mut::visit_item_mod_mut(self, node);
    }

    fn visit_item_impl_mut(&mut self, node: &mut syn::ItemImpl) {
        Self::retain_compiled(&mut node.items);
        visit_mut::visit_item_impl_mut(self, node);
    }

    fn visit_item_trait_mut(&mut self, node: &mut syn::ItemTrait) {
        Self::retain_compiled(&mut node.items);
        visit_mut::visit_item_trait_mut(self, node);
    }

    fn visit_block_mut(&mut self, node: &mut syn::Block) {
        node.stmts
            .retain(|statement| !matches!(statement, syn::Stmt::Item(item) if test_only(item)));
        visit_mut::visit_block_mut(self, node);
    }

    fn visit_fields_named_mut(&mut self, node: &mut syn::FieldsNamed) {
        node.named.pop_punct();
        visit_mut::visit_fields_named_mut(self, node);
    }

    fn visit_fields_unnamed_mut(&mut self, node: &mut syn::FieldsUnnamed) {
        node.unnamed.pop_punct();
        visit_mut::visit_fields_unnamed_mut(self, node);
    }

    fn visit_item_enum_mut(&mut self, node: &mut syn::ItemEnum) {
        node.variants.pop_punct();
        visit_mut::visit_item_enum_mut(self, node);
    }

    fn visit_generics_mut(&mut self, node: &mut syn::Generics) {
        node.params.pop_punct();
        visit_mut::visit_generics_mut(self, node);
    }

    fn visit_where_clause_mut(&mut self, node: &mut syn::WhereClause) {
        node.predicates.pop_punct();
        visit_mut::visit_where_clause_mut(self, node);
    }

    fn visit_angle_bracketed_generic_arguments_mut(
        &mut self,
        node: &mut syn::AngleBracketedGenericArguments,
    ) {
        node.args.pop_punct();
        visit_mut::visit_angle_bracketed_generic_arguments_mut(self, node);
    }

    fn visit_parenthesized_generic_arguments_mut(
        &mut self,
        node: &mut syn::ParenthesizedGenericArguments,
    ) {
        node.inputs.pop_punct();
        visit_mut::visit_parenthesized_generic_arguments_mut(self, node);
    }

    fn visit_signature_mut(&mut self, node: &mut syn::Signature) {
        if node.variadic.is_none() {
            node.inputs.pop_punct();
        }
        visit_mut::visit_signature_mut(self, node);
    }

    fn visit_type_bare_fn_mut(&mut self, node: &mut syn::TypeBareFn) {
        if node.variadic.is_none() {
            node.inputs.pop_punct();
        }
        visit_mut::visit_type_bare_fn_mut(self, node);
    }

    fn visit_expr_closure_mut(&mut self, node: &mut syn::ExprClosure) {
        node.inputs.pop_punct();
        visit_mut::visit_expr_closure_mut(self, node);
    }

    fn visit_expr_call_mut(&mut self, node: &mut syn::ExprCall) {
        node.args.pop_punct();
        visit_mut::visit_expr_call_mut(self, node);
    }

    fn visit_expr_method_call_mut(&mut self, node: &mut syn::ExprMethodCall) {
        node.args.pop_punct();
        visit_mut::visit_expr_method_call_mut(self, node);
    }

    fn visit_expr_struct_mut(&mut self, node: &mut syn::ExprStruct) {
        if node.dot2_token.is_none() {
            node.fields.pop_punct();
        }
        visit_mut::visit_expr_struct_mut(self, node);
    }

    fn visit_pat_struct_mut(&mut self, node: &mut syn::PatStruct) {
        if node.rest.is_none() {
            node.fields.pop_punct();
        }
        visit_mut::visit_pat_struct_mut(self, node);
    }

    fn visit_expr_array_mut(&mut self, node: &mut syn::ExprArray) {
        node.elems.pop_punct();
        visit_mut::visit_expr_array_mut(self, node);
    }

    fn visit_pat_slice_mut(&mut self, node: &mut syn::PatSlice) {
        node.elems.pop_punct();
        visit_mut::visit_pat_slice_mut(self, node);
    }

    fn visit_pat_tuple_struct_mut(&mut self, node: &mut syn::PatTupleStruct) {
        node.elems.pop_punct();
        visit_mut::visit_pat_tuple_struct_mut(self, node);
    }

    fn visit_use_group_mut(&mut self, node: &mut syn::UseGroup) {
        node.items.pop_punct();
        visit_mut::visit_use_group_mut(self, node);
    }

    fn visit_expr_tuple_mut(&mut self, node: &mut syn::ExprTuple) {
        if node.elems.len() > 1 {
            node.elems.pop_punct();
        }
        visit_mut::visit_expr_tuple_mut(self, node);
    }

    fn visit_pat_tuple_mut(&mut self, node: &mut syn::PatTuple) {
        if node.elems.len() > 1 {
            node.elems.pop_punct();
        }
        visit_mut::visit_pat_tuple_mut(self, node);
    }

    fn visit_type_tuple_mut(&mut self, node: &mut syn::TypeTuple) {
        if node.elems.len() > 1 {
            node.elems.pop_punct();
        }
        visit_mut::visit_type_tuple_mut(self, node);
    }

    fn visit_expr_match_mut(&mut self, node: &mut syn::ExprMatch) {
        // A block arm needs no comma to end it, and the last arm none to part it from the next.
        let last = node.arms.len().saturating_sub(1);
        for (at, arm) in node.arms.iter_mut().enumerate() {
            if at == last || matches!(*arm.body, syn::Expr::Block(_)) {
                arm.comma = None;
            }
        }
        visit_mut::visit_expr_match_mut(self, node);
    }
}

/// Whether one of the outer attributes `item` begins with is `#[cfg(test)]`.
///
/// An item's tokens begin with its outer attributes, each a `#` and a bracketed group, so they
/// are read off its tokens whatever kind of item it is.
fn test_only(item: &impl ToTokens) -> bool {
    let tokens: Vec<TokenTree> = item.to_token_stream().into_iter().collect();
    test_only_tokens(&tokens)
}

/// Whether one of the outer attributes the item `tokens` begins with is `#[cfg(test)]`.
fn test_only_tokens(tokens: &[TokenTree]) -> bool {
    tokens
        .as_chunks::<2>()
        .0
        .iter()
        .map_while(|pair| match pair {
            [TokenTree::Punct(pound), TokenTree::Group(body)]
                if pound.as_char() == '#' && body.delimiter() == Delimiter::Bracket =>
            {
                Some(body.stream())
            }
            _ => None,
        })
        .any(|body| {
            let body: Vec<TokenTree> = body.into_iter().collect();
            match body.as_slice() {
                [TokenTree::Ident(cfg), TokenTree::Group(condition)]
                    if cfg == "cfg" && condition.delimiter() == Delimiter::Parenthesis =>
                {
                    let condition: Vec<TokenTree> = condition.stream().into_iter().collect();
                    matches!(condition.as_slice(), [TokenTree::Ident(test)] if test == "test")
                }
                _ => false,
            }
        })
}

/// The number of tokens of the inert attribute `tokens` begins with (`#[..]`, or `#![..]` for an
/// inner one), `None` when they begin with none.
///
/// The lexer turns every doc comment into a `#[doc = ".."]` attribute, so this leaves out the
/// documentation as well, also inside macro invocations whose tokens no parser reads as items.
fn inert_attribute(tokens: &[TokenTree]) -> Option<usize> {
    let [TokenTree::Punct(pound), rest @ ..] = tokens else {
        return None;
    };
    if pound.as_char() != '#' {
        return None;
    }

    let (bang, rest) = match rest {
        [TokenTree::Punct(bang), rest @ ..] if bang.as_char() == '!' => (1, rest),
        _ => (0, rest),
    };
    let [TokenTree::Group(body), ..] = rest else {
        return None;
    };
    if body.delimiter() != Delimiter::Bracket {
        return None;
    }

    match body.stream().into_iter().next() {
        Some(TokenTree::Ident(name)) if INERT_ATTRIBUTES.iter().any(|inert| name == inert) => {
            Some(2 + bang)
        }
        _ => None,
    }
}

/// Writes `stream` to `out` as canonical tokens, without its inert attributes.
fn write_tokens(stream: TokenStream, out: &mut String) {
    let tokens: Vec<TokenTree> = stream.into_iter().collect();
    let mut at = 0;
    while at < tokens.len() {
        if let Some(length) = inert_attribute(&tokens[at..]) {
            at += length;
            continue;
        }

        match &tokens[at] {
            TokenTree::Group(group) => {
                // A group without delimiters comes only of a macro's expansion, never of source
                // text; it is still marked apart from its neighbours.
                let (open, close) = match group.delimiter() {
                    Delimiter::Parenthesis => ('(', ')'),
                    Delimiter::Brace => ('{', '}'),
                    Delimiter::Bracket => ('[', ']'),
                    Delimiter::None => ('\u{2}', '\u{3}'),
                };
                out.push(open);
                write_tokens(group.stream(), out);
                out.push(close);
                out.push(' ');
            }
            TokenTree::Punct(punct) => {
                // A joint punctuation character forms one operator with the next (`->`, `::`,
                // `&&`), so the space that would part them is left out.
                out.push(punct.as_char());
                if punct.spacing() == Spacing::Alone {
                    out.push(' ');
                }
            }
            TokenTree::Ident(ident) => {
                out.push_str(&ident.to_string());
                out.push(' ');
            }
            TokenTree::Literal(literal) => {
                out.push_str(&literal.to_string());
                out.push(' ');
            }
        }
        at += 1;
    }
}
