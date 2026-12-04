//! The derives of the operator crate: a call structure's layout as Rust gives it
//! (`ops::abi::Layout`), and which tensors an operator's call writes (`ops::Args`).
//!
//! A native kernel package receives its call as a `#[repr(C)]` structure of the operator crate,
//! and the package's C header is generated from that definition (`ops::abi`). The header asserts
//! the structure's size and the offset of every field, so the C compiler refuses a declaration
//! that disagrees with Rust; those numbers are what this derive states. Rust has no stable way to
//! enumerate a structure's fields, so the derive reads them from the definition: the field list
//! is written once, where the structure is.

use proc_macro::TokenStream;
use quote::quote;
use syn::{Data, DeriveInput, Error, Fields, parse_macro_input};

/// Implements `crate::abi::Layout` for a `#[repr(C)]` structure with named fields: its name, and
/// each field's name with its byte offset (`core::mem::offset_of!`), in declaration order.
///
/// The implementation names `::ops::abi`, so the derive serves the call structures of the
/// operator crate and of every kernel package. A structure without `#[repr(C)]` has no layout a C declaration can share, and a
/// tuple or unit structure no field names a declaration can carry; both are refused.
#[proc_macro_derive(Layout)]
pub fn layout(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand(&input) {
        Ok(expanded) => expanded.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

fn expand(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let name = &input.ident;

    let mut c_layout = false;
    for attribute in input.attrs.iter().filter(|one| one.path().is_ident("repr")) {
        attribute.parse_nested_meta(|meta| {
            c_layout |= meta.path.is_ident("C");
            // `align(N)` and `packed(N)` carry an argument, which says nothing about whether the
            // layout is C's.
            if meta.input.peek(syn::token::Paren) {
                let argument;
                syn::parenthesized!(argument in meta.input);
                argument.parse::<proc_macro2::TokenStream>()?;
            }
            Ok(())
        })?;
    }
    if !c_layout {
        return Err(Error::new_spanned(
            name,
            "a call structure's layout is shared with C only under `#[repr(C)]`",
        ));
    }

    let Data::Struct(data) = &input.data else {
        return Err(Error::new_spanned(
            name,
            "only a structure has fields to lay out",
        ));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(Error::new_spanned(
            name,
            "a C declaration names its fields: a call structure has named fields",
        ));
    };
    let fields: Vec<_> = fields
        .named
        .iter()
        .filter_map(|field| field.ident.as_ref())
        .collect();

    // A structure's values fold field by field into a launch's fingerprint
    // (`ops::abi::Fields`), so a native entry's call states every value the entry reads.
    Ok(quote! {
        impl ::ops::abi::Layout for #name {
            const NAME: &'static str = ::core::stringify!(#name);
            const FIELDS: &'static [(&'static str, usize)] = &[
                #( (::core::stringify!(#fields), ::core::mem::offset_of!(#name, #fields)) ),*
            ];
        }

        impl ::ops::abi::Fields for #name {
            fn fold(&self, fold: &mut dyn FnMut(::ops::abi::Word)) {
                #( ::ops::abi::Field::fold(&self.#fields, fold); )*
            }
        }

        impl ::ops::abi::Field for #name {
            fn fold(&self, fold: &mut dyn FnMut(::ops::abi::Word)) {
                ::ops::abi::Fields::fold(self, fold);
            }
        }
    })
}

/// Implements `ops::Args` for the arguments of an operator's call: every field marked
/// `#[written]` is a tensor the call writes, an output or an operand it updates in place, and
/// `written` lends them in field order. A field is an `Operand`, an `Option` of one, a `Lent` one
/// (`ops::progress::Lent`), or a `Vec` or an array of them.
///
/// The arguments of an operator a package's kernel computes are marked `#[listed]`: `list` states
/// every field in declaration order as the kernel takes it (`ops::Listed`), the tensors marked
/// `#[written]` as tensors the call writes.
///
/// Arguments marked `#[extents]` state what their call writes of its written tensors themselves
/// (`ops::Extents`), and `extents` returns them.
#[proc_macro_derive(Args, attributes(written, listed, extents))]
pub fn args(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand_args(&input) {
        Ok(expanded) => expanded.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

fn expand_args(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let name = &input.ident;
    let Data::Struct(data) = &input.data else {
        return Err(Error::new_spanned(
            name,
            "an operator's arguments are a structure",
        ));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(Error::new_spanned(
            name,
            "an operator's arguments name their fields",
        ));
    };

    let listed = input
        .attrs
        .iter()
        .any(|attribute| attribute.path().is_ident("listed"));
    let extents = input
        .attrs
        .iter()
        .any(|attribute| attribute.path().is_ident("extents"));
    let mut lists = Vec::new();
    let mut lends = Vec::new();
    for field in &fields.named {
        let ident = field.ident.as_ref();
        let written = field
            .attrs
            .iter()
            .any(|attribute| attribute.path().is_ident("written"));
        lists.push(quote! { ::ops::Listed::list(&self.#ident, #written, &mut listed); });
        if !written {
            continue;
        }
        let outer = match &field.ty {
            syn::Type::Path(path) => path
                .path
                .segments
                .last()
                .map(|segment| segment.ident.to_string()),
            syn::Type::Array(_) => Some("array".to_owned()),
            _ => None,
        };
        lends.push(match outer.as_deref() {
            Some("Option") => {
                quote! { if let Some(tensor) = self.#ident.as_mut() { written.push(tensor); } }
            }
            // A tensor the caller lends or not (`ops::progress::Lent`).
            Some("Lent") => {
                quote! { if let Some(tensor) = self.#ident.0.as_mut() { written.push(tensor); } }
            }
            Some("Vec" | "array") => quote! { written.extend(self.#ident.iter_mut()); },
            _ => quote! { written.push(&mut self.#ident); },
        });
    }

    // The arguments of an operator no package computes keep the trait's `list`, which states none.
    let list = listed.then(|| {
        quote! {
            fn list(&self) -> ::core::option::Option<::std::vec::Vec<::ops::Argument<'_>>> {
                let mut listed = ::std::vec::Vec::new();
                #( #lists )*
                ::core::option::Option::Some(listed)
            }
        }
    });

    // Arguments that state what their call writes of its written tensors implement
    // `ops::Extents` themselves.
    let extents = extents.then(|| {
        quote! {
            fn extents(&self) -> ::core::option::Option<&dyn ::ops::Extents> {
                ::core::option::Option::Some(self)
            }
        }
    });

    let (implementation, types, clause) = input.generics.split_for_impl();
    Ok(quote! {
        impl #implementation ::ops::Args for #name #types #clause {
            fn written(&mut self) -> ::std::vec::Vec<&mut ::ops::Operand> {
                let mut written = ::std::vec::Vec::new();
                #( #lends )*
                written
            }

            #list

            #extents
        }
    })
}
