//! The derive of `proto::reload::Reload`: how a change of each field of a configuration
//! structure takes effect, declared on the field.
//!
//! Every named field carries one `#[reload(...)]` attribute, and a field without one does not
//! compile, so no option is added without stating what its change does:
//!
//! - `#[reload(step)]`, `order`, `generation`, `program`, `epoch`, `daemon`: a change
//!   of the field takes effect that way (`proto::reload::UpdateKind`);
//! - `#[reload(by = path)]`: the effect depends on the old and the new value, and the function
//!   `path(previous: Option<&T>, next: &T) -> UpdateKind` decides it (`previous` is `None` when the
//!   deployment starts from nothing);
//! - `#[reload(fields)]`: the field is a structure that derives `Reload` itself, and each of its
//!   fields declares its own effect, under the path `<field>.<inner field>`;
//! - `#[reload(flatten)]`: the field is a structure that derives `Reload` itself whose fields sit
//!   at the parent's path (`<inner field>` without prefixing `<field>`).
//! - Any non-flattened attribute may also state `rename = "<wire_name>"` (for example
//!   `#[reload(step, rename = "server_config")]`) when the configuration path differs from the
//!   Rust field name.
//!
//! The generated comparison names every field, so it never misses one, and its paths are the
//! configuration's option paths (`scheduler_config.chunked_prefill_size`).

use proc_macro::TokenStream;
use quote::quote;
use syn::spanned::Spanned;
use syn::{Data, DeriveInput, Error, Fields, Ident, parse_macro_input};

/// The effects a field may declare by name, each the variant of `proto::reload::UpdateKind` it
/// stands for.
const EFFECTS: [(&str, &str); 6] = [
    ("step", "Step"),
    ("order", "Order"),
    ("generation", "Generation"),
    ("program", "Program"),
    ("epoch", "Epoch"),
    ("daemon", "Daemon"),
];

/// Implements `proto::reload::Reload` for a structure with named fields from each field's
/// `#[reload(...)]` attribute (module documentation).
#[proc_macro_derive(Reload, attributes(reload))]
pub fn reload(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand(&input) {
        Ok(expanded) => expanded.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// How one field declares its effect.
enum Declared {
    /// A fixed effect, the `UpdateKind` variant's name.
    Fixed(Ident),
    /// A function of the previous and the next value.
    By(syn::Path),
    /// The field's own fields declare theirs, prefixed by this field's key.
    Fields,
    /// The field's own fields declare theirs at the parent's path (no prefix).
    Flatten,
}

/// Parsed `#[reload(...)]` attribute on a field: its reload mode and optional wire key override.
struct FieldReload {
    declared: Declared,
    rename: Option<String>,
}

/// Reads the one `#[reload(...)]` attribute of `field`.
fn declared(field: &syn::Field) -> syn::Result<FieldReload> {
    let name = field.ident.as_ref();
    let mut found: Option<Declared> = None;
    let mut rename: Option<String> = None;
    let mut seen_attr = false;
    for attribute in field
        .attrs
        .iter()
        .filter(|one| one.path().is_ident("reload"))
    {
        if seen_attr {
            return Err(Error::new_spanned(
                attribute,
                "a field declares one effect: one `#[reload(...)]` attribute",
            ));
        }
        seen_attr = true;
        attribute.parse_nested_meta(|meta| {
            if meta.path.is_ident("rename") {
                if rename.is_some() {
                    return Err(meta.error("duplicate `rename` in `#[reload(...)]`"));
                }
                let literal: syn::LitStr = meta.value()?.parse()?;
                rename = Some(literal.value());
                return Ok(());
            }
            if found.is_some() {
                return Err(meta.error("a field declares only one reload effect"));
            }
            if meta.path.is_ident("by") {
                found = Some(Declared::By(meta.value()?.parse()?));
                return Ok(());
            }
            if meta.path.is_ident("fields") {
                found = Some(Declared::Fields);
                return Ok(());
            }
            if meta.path.is_ident("flatten") {
                found = Some(Declared::Flatten);
                return Ok(());
            }
            let effect = EFFECTS
                .iter()
                .find(|(word, _)| meta.path.is_ident(word))
                .ok_or_else(|| {
                    meta.error(
                        "unknown effect: one of step, order, generation, program, epoch, daemon, \
                         `by = function`, `fields`, `flatten`, or `rename = \"...\"`",
                    )
                })?;
            found = Some(Declared::Fixed(Ident::new(effect.1, meta.path.span())));
            Ok(())
        })?;
    }
    let declared = found.ok_or_else(|| {
        Error::new_spanned(
            name,
            "every field states how a change of it takes effect: add `#[reload(...)]`",
        )
    })?;
    if matches!(declared, Declared::Flatten) && rename.is_some() {
        return Err(Error::new_spanned(
            name,
            "`#[reload(flatten)]` cannot be combined with `rename`",
        ));
    }
    Ok(FieldReload { declared, rename })
}

fn expand(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let name = &input.ident;
    let Data::Struct(data) = &input.data else {
        return Err(Error::new_spanned(
            name,
            "only a structure has fields that declare effects",
        ));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(Error::new_spanned(
            name,
            "a configuration structure names its fields, which are its option paths",
        ));
    };

    let mut compared = Vec::new();
    let mut taken = Vec::new();
    let mut epoch_collected = Vec::new();
    for field in &fields.named {
        let Some(ident) = field.ident.as_ref() else {
            return Err(Error::new_spanned(
                field,
                "a configuration field has a name",
            ));
        };
        let FieldReload { declared, rename } = declared(field)?;
        let key = rename.unwrap_or_else(|| ident.to_string());
        let changed = quote! {
            previous.is_none_or(|previous| previous.#ident != next.#ident)
        };
        match declared {
            Declared::Fixed(effect) => {
                compared.push(quote! {
                    if #changed {
                        changes.push(::proto::reload::Change::new(
                            ::proto::reload::join(path, #key),
                            ::proto::reload::UpdateKind::#effect,
                        ));
                    }
                });
                taken.push(quote! {
                    if effect == ::proto::reload::UpdateKind::#effect {
                        self.#ident.clone_from(&next.#ident);
                    }
                });
                if effect == "Epoch" {
                    epoch_collected.push(quote! {
                        fields.insert(
                            ::proto::reload::join(path, #key),
                            ::proto::reload::encode_field(&self.#ident),
                        );
                    });
                }
            }
            Declared::By(function) => {
                compared.push(quote! {
                    if #changed {
                        let effect = #function(previous.map(|previous| &previous.#ident), &next.#ident);
                        changes.push(::proto::reload::Change::new(
                            ::proto::reload::join(path, #key),
                            effect,
                        ));
                    }
                });
                taken.push(quote! {
                    if self.#ident != next.#ident
                        && #function(Some(&self.#ident), &next.#ident) == effect
                    {
                        self.#ident.clone_from(&next.#ident);
                    }
                });
                epoch_collected.push(quote! {
                    if #function(::core::option::Option::None, &self.#ident)
                        == ::proto::reload::UpdateKind::Epoch
                    {
                        fields.insert(
                            ::proto::reload::join(path, #key),
                            ::proto::reload::encode_field(&self.#ident),
                        );
                    }
                });
            }
            Declared::Fields => {
                compared.push(quote! {
                    ::proto::reload::Reload::reload(
                        previous.map(|previous| &previous.#ident),
                        &next.#ident,
                        &::proto::reload::join(path, #key),
                        changes,
                    );
                });
                taken.push(quote! {
                    ::proto::reload::Reload::take(&mut self.#ident, &next.#ident, effect);
                });
                epoch_collected.push(quote! {
                    ::proto::reload::Reload::epoch_fields(
                        &self.#ident,
                        &::proto::reload::join(path, #key),
                        fields,
                    );
                });
            }
            Declared::Flatten => {
                compared.push(quote! {
                    ::proto::reload::Reload::reload(
                        previous.map(|previous| &previous.#ident),
                        &next.#ident,
                        path,
                        changes,
                    );
                });
                taken.push(quote! {
                    ::proto::reload::Reload::take(&mut self.#ident, &next.#ident, effect);
                });
                epoch_collected.push(quote! {
                    ::proto::reload::Reload::epoch_fields(&self.#ident, path, fields);
                });
            }
        }
    }

    let epoch_body = if epoch_collected.is_empty() {
        quote! { let _ = (path, fields); }
    } else {
        quote! { #(#epoch_collected)* }
    };
    let (implemented, arguments, clauses) = input.generics.split_for_impl();
    Ok(quote! {
        impl #implemented ::proto::reload::Reload for #name #arguments #clauses {
            fn reload(
                previous: ::core::option::Option<&Self>,
                next: &Self,
                path: &str,
                changes: &mut ::std::vec::Vec<::proto::reload::Change>,
            ) {
                #(#compared)*
            }

            fn take(&mut self, next: &Self, effect: ::proto::reload::UpdateKind) {
                #(#taken)*
            }

            fn epoch_fields(&self, path: &str, fields: &mut ::proto::reload::EpochFields) {
                #epoch_body
            }
        }
    })
}
