//! The two macros of the interface crate: `#[interface]` on a trait and `#[derive(State)]` on the
//! struct of a model's contexts.

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Data, DeriveInput, Fields, FnArg, ItemTrait, ReturnType, TraitItem, Type, parse_macro_input,
};

/// Marks a trait as an interface: packages register implementations of it under keys, and every
/// call to a registered implementation goes through the base.
///
/// The trait keeps its definition. The macro names the interface and its methods after it
/// and writes its dispatch: the base calls a method by its index in the trait's declaration order, with the
/// method's arguments as one message (`uniserve::abi`). Every argument is a message type, taken
/// by value or by reference, and so is the result.
#[proc_macro_attribute]
pub fn interface(_arguments: TokenStream, item: TokenStream) -> TokenStream {
    let item = parse_macro_input!(item as ItemTrait);
    let name = &item.ident;
    let text = name.to_string();

    let mut arms = Vec::new();
    let mut methods = Vec::new();
    for (index, method) in item
        .items
        .iter()
        .filter_map(|item| match item {
            TraitItem::Fn(method) => Some(method),
            _ => None,
        })
        .enumerate()
    {
        let index = index as u32;
        let ident = &method.sig.ident;
        methods.push(ident.to_string());

        let mut owned = Vec::new();
        let mut names = Vec::new();
        let mut passed = Vec::new();
        for (position, argument) in method.sig.inputs.iter().enumerate() {
            let FnArg::Typed(argument) = argument else {
                continue;
            };
            let local = format_ident!("argument_{position}");
            match &*argument.ty {
                Type::Reference(reference) => {
                    // A borrowed slice arrives as the vector it is a view of.
                    let inner = &reference.elem;
                    match &**inner {
                        Type::Slice(slice) => {
                            let element = &slice.elem;
                            owned.push(quote!(::std::vec::Vec<#element>));
                        }
                        _ => owned.push(quote!(#inner)),
                    }
                    passed.push(match reference.mutability {
                        Some(_) => quote!(&mut #local),
                        None => quote!(&#local),
                    });
                }
                other => {
                    owned.push(quote!(#other));
                    passed.push(quote!(#local));
                }
            }
            names.push(local);
        }

        let call = quote! {
            #[allow(unused_mut)]
            let (#(mut #names,)*): (#(#owned,)*) = ::uniserve::abi::decode(input)?;
            let result = implementation.#ident(#(#passed),*);
        };
        let output = match &method.sig.output {
            ReturnType::Default => quote!(::uniserve::interface::output(&())),
            ReturnType::Type(..) => quote!(::uniserve::interface::output(&result)),
        };

        arms.push(quote! {
            #index => {
                #call
                #output
            }
        });
    }

    quote! {
        #item

        impl ::uniserve::interface::Interface for dyn #name {
            const NAME: &'static str = #text;
            const METHODS: &'static [&'static str] = &[#(#methods),*];

            fn dispatch(
                implementation: &mut Self,
                method: u32,
                input: &[u8],
            ) -> ::uniserve::Result<Vec<u8>> {
                match method {
                    #(#arms)*
                    other => Err(::uniserve::interface::unknown(#text, other)),
                }
            }
        }
    }
    .into()
}

/// Derives [`State`](../uniserve/model/trait.State.html) for a struct whose fields are the
/// contexts of one request, so the base reads each declaration by its field's name.
#[proc_macro_derive(State)]
pub fn state(item: TokenStream) -> TokenStream {
    let item = parse_macro_input!(item as DeriveInput);
    let name = &item.ident;

    let Data::Struct(data) = &item.data else {
        return syn::Error::new_spanned(name, "a state is a struct of contexts")
            .to_compile_error()
            .into();
    };
    let Fields::Named(fields) = &data.fields else {
        return syn::Error::new_spanned(name, "a state names each of its contexts")
            .to_compile_error()
            .into();
    };

    let fields = fields.named.iter().filter_map(|field| field.ident.as_ref());
    let names = fields.clone().map(|field| field.to_string());

    quote! {
        impl ::uniserve::model::State for #name {
            fn contexts(&mut self) -> Vec<(&'static str, &mut ::uniserve::context::Context)> {
                vec![#((#names, &mut self.#fields)),*]
            }
        }
    }
    .into()
}
