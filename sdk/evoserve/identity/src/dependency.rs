//! The items of a path dependency that the identified crate reaches.
//!
//! The interface crate compiles items of its path dependencies into every module and uses them
//! across the boundary: it re-exports them, encodes them and calls them. Those items are part of
//! the ABI as much as the crate's own, so the identity covers them; the rest of the dependency,
//! which no module compiles from the crate's reach, is left out, and an edit of it keeps the
//! identity.
//!
//! What the crate reaches is derived from its sources, with no list of items: every path the
//! crate's tokens state that begins with the dependency's name (`evoserve_core::storage::Medium`,
//! a `use` tree's every leaf) is resolved in the dependency's module tree, and what it names is
//! reached, a module whole with its submodules. From there:
//!
//! - an item reaches the items its tokens name in its module's scope: its module's items, its
//!   child modules' as path prefixes, its `use` and glob imports, and `crate::`, `self::` and
//!   `super::` paths. A field or method name after `.` is no path;
//! - an item reaches every implementation whose self type names it, wherever in the dependency
//!   it lies (an implementation of a trait is reached with its type, not with the trait), and a
//!   blanket implementation (`impl<T: Bound> Trait for T`) with its trait and bounds;
//! - an item reaches every item-position macro invocation that names it, an invocation the macro
//!   it invokes, and an item inside a braced invocation (`verus! { .. }`) that macro;
//! - a name no item declares reaches every macro definition and invocation that states it, which
//!   may expand to it; failing that it is a local, a generic parameter or an item of another
//!   crate, and reaches nothing. A path that lies within the dependency (from `crate`, `self`,
//!   `super` or a name of the item's scope) and names nothing fails the identity instead, as a
//!   reference of the crate that names nothing does: what cannot be resolved is never left out
//!   in silence;
//! - a public `use` item of a module reached whole reaches what it re-exports, modules whole; a
//!   private one only resolves names.
//!
//! The dependency is read as tokens, not parsed as Rust, because its items may lie in the body
//! of an item-position macro invocation (`verus! { .. }`), whose syntax only the macro knows. An
//! invocation's braced body is read as items of the module it lies in, and an item ends as its
//! first keyword says ([`Ending`]). The resolution follows names, not types, so where a name is
//! ambiguous (two items of one name, an implementation whose self type is generic) it reaches
//! every candidate: it errs toward covering more than the compiler would use.

use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr as _;

use proc_macro2::{Delimiter, Spacing, TokenStream, TokenTree};

use crate::Error;

/// A crate the identified crate depends on by path, whose sources the identity reads.
pub struct Dependency<'a> {
    /// The name Rust paths name the crate by (`evoserve_core`).
    pub name: &'a str,
    /// Its Rust sources, each as its path in the crate (`/`-separated, `src/lib.rs` the root)
    /// and its text.
    pub sources: Vec<(&'a str, &'a str)>,
}

/// The kind of an item, as far as the resolution needs it.
enum Kind {
    /// An item with a name: a type, a type alias, a trait, a function, a constant or a static.
    Named(String),
    /// A `macro_rules!` definition: its name, and every identifier of its rules, among them the
    /// names of the items its expansions define.
    Macro {
        name: String,
        identifiers: BTreeSet<String>,
    },
    /// An implementation, reached with the items its self type names: for a blanket
    /// implementation (`impl<T: Bound> Trait for T`), with the trait and the bounds its header
    /// names, since it implements the trait for every type that meets them.
    Implementation(BTreeSet<String>),
    /// An item-position macro invocation whose body holds no items, or a token run that names no
    /// kind: reached with every item one of its identifiers names, and by a name a reached item
    /// states that resolves to no item, which its expansion may define.
    Unnamed(BTreeSet<String>),
    /// A `use` item and its bindings, which resolve the names of its module; a public one
    /// (`pub use`) re-exports what it binds.
    Use {
        public: bool,
        bindings: Vec<Binding>,
    },
    /// An inner attribute or an `extern crate` item.
    Other,
}

/// One name a `use` item binds: `name` for the item at `path`, or every name of the module at
/// `path` for a glob (`name` is `None`).
struct Binding {
    name: Option<String>,
    path: Vec<String>,
}

/// One item of the dependency.
struct Item {
    /// The index of the source the item lies in, and its position among that source's items.
    source: usize,
    position: usize,
    /// The module whose scope resolves the names the item states.
    module: usize,
    tokens: Vec<TokenTree>,
    kind: Kind,
    /// The names of the macros whose braced invocations the item lies in (`verus`), which its
    /// expansion depends on.
    macros: Vec<String>,
}

/// One module of the dependency's module tree; module 0 is the crate root.
struct Module {
    parent: Option<usize>,
    children: BTreeMap<String, usize>,
    items: Vec<usize>,
}

/// What a path names.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Target {
    Module(usize),
    Item(usize),
}

/// The dependency's module tree, read from its sources.
struct Crate<'a> {
    /// The sources' paths and texts, in the order of their paths.
    sources: Vec<(&'a str, &'a str)>,
    modules: Vec<Module>,
    items: Vec<Item>,
}

/// The sources of `dependency` the identified crate reaches through `references` (its paths
/// that begin with the dependency's name), each as its path in the dependency and the canonical
/// tokens of its reached items in their order there, in the order of their paths.
///
/// # Errors
///
/// [`Error`] for a source that does not lex, a module the dependency declares and holds no source
/// of, a reference that names nothing of the dependency, and a path a reached item states within
/// the dependency (from `crate`, `self`, `super` or a name of its scope) that names nothing: an
/// identity that silently left out what the crate reaches would let two different ABIs share it.
pub(crate) fn reached(
    dependency: &Dependency<'_>,
    references: &BTreeSet<Vec<String>>,
) -> Result<Vec<(String, String)>, Error> {
    let krate = Crate::read(dependency)?;

    let mut reach = Reach {
        krate: &krate,
        reached: BTreeSet::new(),
        pending: Vec::new(),
        implementations: krate.index(|kind| match kind {
            Kind::Implementation(names) => Some(names),
            _ => None,
        }),
        invocations: krate.index(|kind| match kind {
            Kind::Unnamed(names) => Some(names),
            _ => None,
        }),
        expansions: krate.index(|kind| match kind {
            Kind::Unnamed(names)
            | Kind::Macro {
                identifiers: names, ..
            } => Some(names),
            _ => None,
        }),
    };
    for reference in references {
        let path = &reference[1..];
        let mut targets = krate.resolve(0, path);

        // A name no item declares may be one a macro of the dependency expands to.
        if targets.is_empty()
            && let Some(name) = path.last()
            && let Some(expansions) = reach.expansions.get(name.as_str())
        {
            targets.extend(expansions.iter().map(|&item| Target::Item(item)));
        }
        if targets.is_empty() {
            return Err(Error {
                path: reference.join("::"),
                reason: format!("names nothing of the path dependency `{}`", dependency.name),
            });
        }
        for target in targets {
            reach.target(target);
        }
    }
    reach.close()?;

    // The reached items, grouped by their source and in their order there.
    let mut by_source: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for &index in &reach.reached {
        let item = &krate.items[index];
        by_source
            .entry(item.source)
            .or_default()
            .push((item.position, index));
    }
    Ok(by_source
        .into_iter()
        .map(|(source, mut items)| {
            items.sort_unstable();
            let mut tokens = String::new();
            for (_, index) in items {
                let item = krate.items[index].tokens.iter().cloned().collect();
                crate::write_tokens(item, &mut tokens);
            }
            (krate.sources[source].0.to_owned(), tokens)
        })
        .collect())
}

/// Every path `tokens` state that begins with the identifier `name`, each as its segments; a
/// `use` tree's braced groups are expanded into a path for each leaf, and a glob ends its path.
pub(crate) fn references(tokens: TokenStream, name: &str, found: &mut BTreeSet<Vec<String>>) {
    let tokens: Vec<TokenTree> = tokens.into_iter().collect();
    for at in 0..tokens.len() {
        match &tokens[at] {
            TokenTree::Ident(ident) if ident == name && !continues_path(&tokens, at) => {
                path_from(&tokens[at + 1..], vec![name.to_owned()], found);
            }
            TokenTree::Group(group) => references(group.stream(), name, found),
            _ => {}
        }
    }
}

/// Whether the identifier at `at` continues a path (`a::b`) rather than beginning one.
fn continues_path(tokens: &[TokenTree], at: usize) -> bool {
    at >= 2 && is_separator(&tokens[at - 2..at])
}

/// Whether `tokens` begin with the path separator `::`.
fn is_separator(tokens: &[TokenTree]) -> bool {
    matches!(
        tokens,
        [TokenTree::Punct(first), TokenTree::Punct(second), ..]
            if first.as_char() == ':' && first.spacing() == Spacing::Joint && second.as_char() == ':'
    )
}

/// Records the path `prefix` continues with in `rest`: its further `::`-separated segments, each
/// leaf of a braced group after a separator, or a glob.
fn path_from(rest: &[TokenTree], mut prefix: Vec<String>, found: &mut BTreeSet<Vec<String>>) {
    let mut at = 0;
    while is_separator(&rest[at..]) {
        match rest.get(at + 2) {
            Some(TokenTree::Ident(segment)) => {
                prefix.push(segment.to_string());
                at += 3;
            }
            Some(TokenTree::Group(group)) if group.delimiter() == Delimiter::Brace => {
                let inner: Vec<TokenTree> = group.stream().into_iter().collect();
                for leaf in
                    inner.split(|token| matches!(token, TokenTree::Punct(p) if p.as_char() == ','))
                {
                    match leaf {
                        [] => {}
                        [TokenTree::Ident(first), tail @ ..] => {
                            let mut path = prefix.clone();
                            path.push(first.to_string());
                            path_from(tail, path, found);
                        }
                        // A glob or `self` alone names the prefix's module.
                        _ => {
                            found.insert(prefix.clone());
                        }
                    }
                }
                return;
            }
            // A glob or a turbofish (`::*`, `::<T>`) ends the path.
            _ => break,
        }
    }
    found.insert(prefix);
}

impl<'a> Crate<'a> {
    /// Reads the module tree of `dependency` from its root `src/lib.rs`.
    fn read(dependency: &Dependency<'a>) -> Result<Self, Error> {
        let mut sources = dependency.sources.clone();
        sources.sort_unstable_by_key(|&(path, _)| path);

        let mut krate = Self {
            sources,
            modules: Vec::new(),
            items: Vec::new(),
        };
        krate.module("src/lib.rs", None)?;
        Ok(krate)
    }

    /// Reads the module whose source is `path` into the tree, a child of `parent`, and returns
    /// its index.
    fn module(&mut self, path: &str, parent: Option<usize>) -> Result<usize, Error> {
        let source = self
            .sources
            .binary_search_by_key(&path, |&(path, _)| path)
            .map_err(|_| Error {
                path: path.to_owned(),
                reason: "is a module of the path dependency that no source holds".to_owned(),
            })?;
        let tokens = TokenStream::from_str(self.sources[source].1).map_err(|error| Error {
            path: path.to_owned(),
            reason: format!("does not lex as Rust: {error}"),
        })?;

        // A module's children lie beside `lib.rs` and `mod.rs`, and in the directory named for
        // the module otherwise (`storage.rs`, `storage/requests.rs`).
        let directory = match path.rsplit_once('/') {
            Some((directory, "lib.rs" | "mod.rs")) => directory.to_owned(),
            _ => path.trim_end_matches(".rs").to_owned(),
        };

        let module = self.modules.len();
        self.modules.push(Module {
            parent,
            children: BTreeMap::new(),
            items: Vec::new(),
        });
        let mut position = 0;
        self.items_of(module, source, &directory, tokens, &[], &mut position)?;
        Ok(module)
    }

    /// Reads the items of `tokens` into `module`, from `source`, whose child modules lie in
    /// `directory`, within the braced invocations of `macros`.
    fn items_of(
        &mut self,
        module: usize,
        source: usize,
        directory: &str,
        tokens: TokenStream,
        macros: &[String],
        position: &mut usize,
    ) -> Result<(), Error> {
        for tokens in split(tokens.into_iter().collect()) {
            if crate::test_only_tokens(&tokens) {
                continue;
            }

            match classify(&tokens) {
                Shape::Module { name, body: None } => {
                    let file = format!("{directory}/{name}.rs");
                    let path = if self.sources.iter().any(|&(path, _)| path == file) {
                        file
                    } else {
                        format!("{directory}/{name}/mod.rs")
                    };
                    let child = self.module(&path, Some(module))?;
                    self.modules[module].children.insert(name, child);
                }
                Shape::Module {
                    name,
                    body: Some(body),
                } => {
                    let child = self.modules.len();
                    self.modules.push(Module {
                        parent: Some(module),
                        children: BTreeMap::new(),
                        items: Vec::new(),
                    });
                    self.modules[module].children.insert(name.clone(), child);
                    let inner = format!("{directory}/{name}");
                    self.items_of(child, source, &inner, body, macros, position)?;
                }
                // The braced body of an item-position macro invocation holds items of the
                // module it lies in (`verus! { .. }`), each of which depends on the macro.
                Shape::Items { name, body } => {
                    let mut within = macros.to_vec();
                    within.push(name);
                    self.items_of(module, source, directory, body, &within, position)?;
                }
                Shape::Item(kind) => {
                    let index = self.items.len();
                    self.items.push(Item {
                        source,
                        position: *position,
                        module,
                        tokens,
                        kind,
                        macros: macros.to_vec(),
                    });
                    self.modules[module].items.push(index);
                    *position += 1;
                }
            }
        }
        Ok(())
    }

    /// The items whose kind `names` gives identifiers for, by each of those identifiers.
    fn index(
        &self,
        names: impl Fn(&Kind) -> Option<&BTreeSet<String>>,
    ) -> BTreeMap<&str, Vec<usize>> {
        let mut index: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (at, item) in self.items.iter().enumerate() {
            for name in names(&item.kind).into_iter().flatten() {
                index.entry(name.as_str()).or_default().push(at);
            }
        }
        index
    }

    /// Whether `path`, stated in `module`, lies within the dependency: it begins at `crate`,
    /// `self` or `super`, or at a name of the module's scope, and goes on past it.
    fn within(&self, module: usize, path: &[String]) -> bool {
        match path {
            [first, _, ..] => {
                matches!(first.as_str(), "crate" | "self" | "super")
                    || !self.resolve(module, std::slice::from_ref(first)).is_empty()
            }
            _ => false,
        }
    }

    /// What `path` names when stated in `module`; nothing for a path of another crate or of no
    /// item.
    fn resolve(&self, module: usize, path: &[String]) -> BTreeSet<Target> {
        let mut visited = BTreeSet::new();
        self.resolve_in(module, path, &mut visited)
    }

    fn resolve_in(
        &self,
        module: usize,
        path: &[String],
        visited: &mut BTreeSet<(usize, String)>,
    ) -> BTreeSet<Target> {
        let mut targets = BTreeSet::from([Target::Module(module)]);
        for (at, segment) in path.iter().enumerate() {
            let mut next = BTreeSet::new();
            for target in targets {
                match (target, segment.as_str()) {
                    (Target::Module(_), "crate") if at == 0 => {
                        next.insert(Target::Module(0));
                    }
                    (Target::Module(current), "self") => {
                        next.insert(Target::Module(current));
                    }
                    (Target::Module(current), "super") => {
                        if let Some(parent) = self.modules[current].parent {
                            next.insert(Target::Module(parent));
                        }
                    }
                    (Target::Module(current), name) => {
                        next.extend(self.lookup(current, name, visited));
                    }
                    // A path that goes on past an item names one of its associated items or
                    // variants, which the item's tokens and implementations hold.
                    (Target::Item(item), _) => {
                        next.insert(Target::Item(item));
                    }
                }
            }
            targets = next;
        }
        targets
    }

    /// What `name` names in the scope of `module`: its child module, its items of that name, and
    /// what its imports bind to the name (a glob's only when nothing else binds it).
    fn lookup(
        &self,
        module: usize,
        name: &str,
        visited: &mut BTreeSet<(usize, String)>,
    ) -> BTreeSet<Target> {
        if !visited.insert((module, name.to_owned())) {
            return BTreeSet::new();
        }

        let mut targets = BTreeSet::new();
        if let Some(&child) = self.modules[module].children.get(name) {
            targets.insert(Target::Module(child));
        }

        let mut globs = Vec::new();
        for &index in &self.modules[module].items {
            match &self.items[index].kind {
                Kind::Named(named) | Kind::Macro { name: named, .. } if named == name => {
                    targets.insert(Target::Item(index));
                }
                Kind::Use { bindings, .. } => {
                    for binding in bindings {
                        match &binding.name {
                            Some(bound) if bound == name => {
                                targets.extend(self.resolve_in(module, &binding.path, visited));
                            }
                            None => globs.push(&binding.path),
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }

        if targets.is_empty() {
            for glob in globs {
                for target in self.resolve_in(module, glob, visited) {
                    if let Target::Module(imported) = target {
                        targets.extend(self.lookup(imported, name, visited));
                    }
                }
            }
        }
        targets
    }
}

/// The closure of what the identified crate reaches in a dependency.
struct Reach<'k, 'a> {
    krate: &'k Crate<'a>,
    reached: BTreeSet<usize>,
    pending: Vec<usize>,
    /// The implementations, by the names they are reached with ([`Kind::Implementation`]).
    implementations: BTreeMap<&'k str, Vec<usize>>,
    /// The macro invocations and unnamed token runs, by each identifier they state.
    invocations: BTreeMap<&'k str, Vec<usize>>,
    /// What may define a name no item declares: the invocations and the macro definitions, by
    /// each identifier they state.
    expansions: BTreeMap<&'k str, Vec<usize>>,
}

impl Reach<'_, '_> {
    /// Reaches what `target` names: an item, or every item of a module and its submodules.
    fn target(&mut self, target: Target) {
        match target {
            Target::Item(item) => self.item(item),
            Target::Module(module) => {
                let mut modules = vec![module];
                while let Some(module) = modules.pop() {
                    let module = &self.krate.modules[module];
                    for &item in &module.items {
                        self.item(item);
                    }
                    modules.extend(module.children.values().copied());
                }
            }
        }
    }

    fn item(&mut self, item: usize) {
        if self.reached.insert(item) {
            self.pending.push(item);
        }
    }

    /// Follows every reached item to what it reaches, until nothing new is reached.
    ///
    /// # Errors
    ///
    /// [`Error`] for a path a reached item states within the dependency that names nothing.
    fn close(&mut self) -> Result<(), Error> {
        while let Some(index) = self.pending.pop() {
            let item = &self.krate.items[index];

            // A named item reaches its implementations and the invocations that name it.
            if let Kind::Named(name) | Kind::Macro { name, .. } = &item.kind {
                for index in [&self.implementations, &self.invocations]
                    .into_iter()
                    .filter_map(|index| index.get(name.as_str()))
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>()
                {
                    self.item(index);
                }
            }

            // A public `use` item reached with its module reaches what it re-exports, modules
            // whole; a private one only resolves names, which the items that state them follow.
            // Any other item reaches the items its tokens name, and the macros its body is the
            // input of; a module it names (a path's prefix, or an identifier that happens to name
            // one) is no item it uses.
            let (mut paths, modules) = match &item.kind {
                Kind::Use {
                    public: true,
                    bindings,
                } => (
                    bindings
                        .iter()
                        .map(|binding| binding.path.clone())
                        .collect(),
                    true,
                ),
                Kind::Use { public: false, .. } => (BTreeSet::new(), false),
                _ => {
                    let mut paths = BTreeSet::new();
                    named_paths(&item.tokens, &mut paths);
                    (paths, false)
                }
            };
            paths.extend(item.macros.iter().map(|name| vec![name.clone()]));

            for path in paths {
                let targets = self.krate.resolve(item.module, &path);
                if targets.is_empty() {
                    if self.krate.within(item.module, &path) {
                        return Err(Error {
                            path: self.krate.sources[item.source].0.to_owned(),
                            reason: format!(
                                "states `{}`, which names nothing the identity can resolve",
                                path.join("::")
                            ),
                        });
                    }

                    // A name no item declares is a local, a generic parameter, an item of
                    // another crate, or one a macro of the dependency expands to: whatever may
                    // expand to it is reached.
                    if let [name] = path.as_slice()
                        && let Some(expansions) = self.expansions.get(name.as_str())
                    {
                        for index in expansions.clone() {
                            self.item(index);
                        }
                    }
                    continue;
                }

                for target in targets {
                    if modules || matches!(target, Target::Item(_)) {
                        self.target(target);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Every path `tokens` state, each from its first segment; a field or method name after `.` is
/// no path.
fn named_paths(tokens: &[TokenTree], found: &mut BTreeSet<Vec<String>>) {
    for at in 0..tokens.len() {
        let after_dot =
            at > 0 && matches!(&tokens[at - 1], TokenTree::Punct(dot) if dot.as_char() == '.');
        match &tokens[at] {
            TokenTree::Ident(ident) if !continues_path(tokens, at) && !after_dot => {
                path_from(&tokens[at + 1..], vec![ident.to_string()], found);
            }
            TokenTree::Group(group) => {
                let inner: Vec<TokenTree> = group.stream().into_iter().collect();
                named_paths(&inner, found);
            }
            _ => {}
        }
    }
}

/// What a run of an item's tokens is.
enum Shape {
    /// A module: `mod name;`, or `mod name { body }`.
    Module {
        name: String,
        body: Option<TokenStream>,
    },
    /// An item-position macro invocation `name! { body }` whose braced body holds items.
    Items {
        name: String,
        body: TokenStream,
    },
    Item(Kind),
}

/// The keywords that name the item after them.
const NAMING: &[&str] = &[
    "struct", "enum", "union", "trait", "fn", "const", "static", "type",
];

/// How an item ends, which its first keyword decides.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ending {
    /// At its `;` alone, whatever braces it holds: `const`, `static`, `type`, `use`,
    /// `extern crate`.
    Semicolon,
    /// At its `;` or its first braced body: a type, a trait, an implementation, a module, a
    /// macro invocation.
    Body,
    /// At its `;` or its braced body, which follows its signature and the clauses of its
    /// specification (`requires`, `ensures`, `decreases` ..), whose expressions may hold braces
    /// of their own: a function.
    Function,
}

/// The keywords that open a function's specification clauses, whose expressions may hold braced
/// groups before the function's body.
const CLAUSES: &[&str] = &[
    "requires",
    "ensures",
    "recommends",
    "decreases",
    "returns",
    "opens_invariants",
    "no_unwind",
];

/// The words an item may begin with past its attributes: its visibility, its qualifiers (Verus'
/// modes among them) and its keyword.
const ITEM_WORDS: &[&str] = &[
    "pub",
    "fn",
    "struct",
    "enum",
    "union",
    "trait",
    "impl",
    "mod",
    "const",
    "static",
    "type",
    "use",
    "extern",
    "unsafe",
    "async",
    "default",
    "macro_rules",
    "spec",
    "proof",
    "exec",
    "open",
    "closed",
    "broadcast",
    "tracked",
    "ghost",
    "uninterp",
    "axiom",
];

/// Splits `tokens` into items: each with its attributes, ending as its first keyword says
/// ([`Ending`]). An inner attribute (`#![..]`) is an item of its own.
fn split(tokens: Vec<TokenTree>) -> Vec<Vec<TokenTree>> {
    let mut items = Vec::new();
    let mut current: Vec<TokenTree> = Vec::new();

    // How the current item ends, once its first keyword says so: a later keyword (a `const`
    // generic parameter, a `type` in a bound) does not decide it again.
    let mut ending: Option<Ending> = None;
    // Whether the current function has opened its specification clauses.
    let mut in_clauses = false;

    let mut at = 0;
    while at < tokens.len() {
        if current.is_empty() && is_inner_attribute(&tokens[at..]) {
            items.push(tokens[at..at + 3].to_vec());
            at += 3;
            continue;
        }

        let token = tokens[at].clone();
        let ends = match &token {
            TokenTree::Ident(ident) => {
                if ending.is_none() {
                    ending = item_ending(ident, tokens.get(at + 1));
                } else if ending == Some(Ending::Function)
                    && CLAUSES.iter().any(|clause| ident == clause)
                {
                    in_clauses = true;
                }
                false
            }
            TokenTree::Punct(punct) => punct.as_char() == ';',
            TokenTree::Group(group) if group.delimiter() == Delimiter::Brace => match ending {
                Some(Ending::Semicolon) => false,
                // A braced group within the clauses is the body only when an item, or nothing,
                // follows it.
                Some(Ending::Function) if in_clauses => begins_item(&tokens[at + 1..]),
                _ => true,
            },
            TokenTree::Group(_) | TokenTree::Literal(_) => false,
        };

        current.push(token);
        if ends {
            items.push(std::mem::take(&mut current));
            ending = None;
            in_clauses = false;
        }
        at += 1;
    }
    if !current.is_empty() {
        items.push(current);
    }
    items
}

/// How the item whose first keyword is `word` ends, `None` when `word` is no keyword that
/// decides it (a visibility, a qualifier, one of Verus' modes).
fn item_ending(word: &proc_macro2::Ident, next: Option<&TokenTree>) -> Option<Ending> {
    let word = word.to_string();
    let next_is = |expected: &[&str]| matches!(next, Some(TokenTree::Ident(next)) if expected.iter().any(|word| next == word));

    match word.as_str() {
        // `const fn` is a function, which its `fn` decides.
        "const" if next_is(&["fn", "unsafe", "async", "extern"]) => None,
        "const" | "static" | "type" | "use" => Some(Ending::Semicolon),
        "extern" if next_is(&["crate"]) => Some(Ending::Semicolon),
        "fn" => Some(Ending::Function),
        "struct" | "enum" | "union" | "trait" | "impl" | "mod" => Some(Ending::Body),
        _ if matches!(next, Some(TokenTree::Punct(bang)) if bang.as_char() == '!') => {
            Some(Ending::Body)
        }
        _ => None,
    }
}

/// Whether `tokens` are empty or begin an item: an attribute, an item's word, or a macro
/// invocation.
fn begins_item(tokens: &[TokenTree]) -> bool {
    match tokens {
        [] => true,
        [TokenTree::Punct(pound), ..] => pound.as_char() == '#',
        [TokenTree::Ident(_), TokenTree::Punct(bang), ..] if bang.as_char() == '!' => true,
        [TokenTree::Ident(word), ..] => ITEM_WORDS.iter().any(|item| word == item),
        _ => false,
    }
}

/// Whether `tokens` begin with an inner attribute: `#`, `!` and a bracketed group.
fn is_inner_attribute(tokens: &[TokenTree]) -> bool {
    matches!(
        tokens,
        [TokenTree::Punct(pound), TokenTree::Punct(bang), TokenTree::Group(body), ..]
            if pound.as_char() == '#' && bang.as_char() == '!' && body.delimiter() == Delimiter::Bracket
    )
}

/// The shape of the item `tokens`, read past its attributes and qualifiers.
fn classify(tokens: &[TokenTree]) -> Shape {
    // The item's tokens past its outer attributes (`#` and a bracketed group each).
    let mut at = 0;
    while matches!(
        &tokens[at..],
        [TokenTree::Punct(pound), TokenTree::Group(body), ..]
            if pound.as_char() == '#' && body.delimiter() == Delimiter::Bracket
    ) {
        at += 2;
    }
    let body = &tokens[at..];

    if is_inner_attribute(body) {
        return Shape::Item(Kind::Other);
    }

    for (offset, token) in body.iter().enumerate() {
        let TokenTree::Ident(ident) = token else {
            continue;
        };
        let next = body.get(offset + 1);
        let word = ident.to_string();

        // A macro invocation: `macro_rules! name { .. }` defines the macro `name`; another's
        // braced body holds items, and its other bodies are reached by the names they state.
        if matches!(next, Some(TokenTree::Punct(bang)) if bang.as_char() == '!') {
            if word == "macro_rules"
                && let Some(TokenTree::Ident(name)) = body.get(offset + 2)
            {
                return Shape::Item(Kind::Macro {
                    name: name.to_string(),
                    identifiers: identifiers(&body[offset + 3..]),
                });
            }
            return match body.last() {
                Some(TokenTree::Group(group)) if group.delimiter() == Delimiter::Brace => {
                    Shape::Items {
                        name: word,
                        body: group.stream(),
                    }
                }
                _ => Shape::Item(Kind::Unnamed(identifiers(body))),
            };
        }

        match word.as_str() {
            "mod" => {
                let Some(TokenTree::Ident(name)) = next else {
                    break;
                };
                let body = match body.last() {
                    Some(TokenTree::Group(group)) if group.delimiter() == Delimiter::Brace => {
                        Some(group.stream())
                    }
                    _ => None,
                };
                return Shape::Module {
                    name: name.to_string(),
                    body,
                };
            }
            "use" => {
                let public = body[..offset]
                    .iter()
                    .any(|token| matches!(token, TokenTree::Ident(word) if word == "pub"));
                let mut bindings = Vec::new();
                use_tree(&body[offset + 1..], Vec::new(), &mut bindings);
                return Shape::Item(Kind::Use { public, bindings });
            }
            "impl" => {
                // The header: the tokens before the implementation's braced body.
                let header = match body.last() {
                    Some(TokenTree::Group(group)) if group.delimiter() == Delimiter::Brace => {
                        &body[offset + 1..body.len() - 1]
                    }
                    _ => &body[offset + 1..],
                };
                return Shape::Item(Kind::Implementation(implemented(header)));
            }
            "extern" if matches!(next, Some(TokenTree::Ident(next)) if next == "crate") => {
                return Shape::Item(Kind::Other);
            }
            _ => {}
        }

        let qualifies_fn = matches!(next, Some(TokenTree::Ident(next)) if next == "fn" || next == "unsafe" || next == "async" || next == "extern");
        if NAMING.contains(&word.as_str())
            && !(word == "const" && qualifies_fn)
            && let Some(TokenTree::Ident(name)) = next
        {
            return Shape::Item(Kind::Named(name.to_string()));
        }
    }

    Shape::Item(Kind::Unnamed(identifiers(body)))
}

/// The names the implementation whose header (past `impl`) is `header` is reached with: the
/// identifiers of its self type (the tokens after its `for` when it implements a trait, after its
/// generic parameters otherwise, up to its `where` clause), so an implementation of a trait is
/// reached with its type, not with the trait. A blanket implementation, whose self type is one of
/// its own generic parameters (`impl<T: Bound> Trait for T`, `impl<T> Trait for &T`), implements
/// the trait for every type that meets its bounds, so it is reached with every name of its
/// header past the parameter list: the trait, the bounds and the `where` clause.
fn implemented(header: &[TokenTree]) -> BTreeSet<String> {
    // The generic parameters `<..>`, whose angle brackets are punctuation, not groups: each
    // parameter's name is the identifier that opens it, after `<` or a `,` at depth one.
    let mut parameters = BTreeSet::new();
    let mut start = 0;
    if matches!(header.first(), Some(TokenTree::Punct(open)) if open.as_char() == '<') {
        let mut depth = 0_usize;
        for (at, token) in header.iter().enumerate() {
            match token {
                TokenTree::Punct(punct) if punct.as_char() == '<' => depth += 1,
                TokenTree::Punct(punct)
                    if punct.as_char() == '>'
                        && !matches!(&header[at - 1], TokenTree::Punct(arrow) if arrow.as_char() == '-') =>
                {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        start = at + 1;
                        break;
                    }
                }
                TokenTree::Ident(name)
                    if depth == 1
                        && matches!(&header[at - 1], TokenTree::Punct(opens) if opens.as_char() == '<' || opens.as_char() == ',') =>
                {
                    parameters.insert(name.to_string());
                }
                _ => {}
            }
        }
    }
    let header = &header[start..];

    let end = header
        .iter()
        .position(|token| matches!(token, TokenTree::Ident(word) if word == "where"))
        .unwrap_or(header.len());
    let self_type = match header[..end]
        .iter()
        .rposition(|token| matches!(token, TokenTree::Ident(word) if word == "for"))
    {
        Some(at) => &header[at + 1..end],
        None => &header[..end],
    };

    let names = identifiers(self_type);
    if names
        .iter()
        .all(|name| parameters.contains(name) || name == "mut")
    {
        identifiers(header)
    } else {
        names
    }
}

/// Every identifier of `tokens`, in groups too.
fn identifiers(tokens: &[TokenTree]) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for token in tokens {
        match token {
            TokenTree::Ident(ident) => {
                found.insert(ident.to_string());
            }
            TokenTree::Group(group) => {
                let inner: Vec<TokenTree> = group.stream().into_iter().collect();
                found.extend(identifiers(&inner));
            }
            _ => {}
        }
    }
    found
}

/// The bindings of the `use` tree `tokens` (past `use`, up to its `;`) under `prefix`.
fn use_tree(tokens: &[TokenTree], mut prefix: Vec<String>, bindings: &mut Vec<Binding>) {
    let mut at = 0;
    while at < tokens.len() {
        match &tokens[at] {
            TokenTree::Ident(ident) if ident == "as" => {
                // `path as name` binds `name`; `path as _` binds nothing a path names.
                if let Some(TokenTree::Ident(alias)) = tokens.get(at + 1)
                    && alias != "_"
                {
                    bindings.push(Binding {
                        name: Some(alias.to_string()),
                        path: prefix,
                    });
                }
                return;
            }
            TokenTree::Ident(ident) => prefix.push(ident.to_string()),
            TokenTree::Punct(punct) if punct.as_char() == '*' => {
                bindings.push(Binding {
                    name: None,
                    path: prefix,
                });
                return;
            }
            TokenTree::Group(group) if group.delimiter() == Delimiter::Brace => {
                let inner: Vec<TokenTree> = group.stream().into_iter().collect();
                for tree in
                    inner.split(|token| matches!(token, TokenTree::Punct(p) if p.as_char() == ','))
                {
                    if !tree.is_empty() {
                        use_tree(tree, prefix.clone(), bindings);
                    }
                }
                return;
            }
            _ => {}
        }
        at += 1;
    }

    // `a::b::self` binds `b`, `a::b` binds `b`.
    if prefix.last().is_some_and(|last| last == "self") {
        prefix.pop();
    }
    if let Some(name) = prefix.last() {
        bindings.push(Binding {
            name: Some(name.clone()),
            path: prefix,
        });
    }
}
