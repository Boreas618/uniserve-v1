//! The two macros of the interface crate: `#[interface]` on a trait and `#[derive(Contexts)]` on
//! the struct of a model's contexts.

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::{
    Data, DeriveInput, Fields, FnArg, GenericArgument, ItemTrait, LitStr, PathArguments,
    ReturnType, Token, TraitItem, Type, parse_macro_input,
};

/// Optional arguments to `#[interface]`, such as `#[interface(name = "Tensor")]`.
struct InterfaceArgs {
    name: Option<LitStr>,
}

impl Parse for InterfaceArgs {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.is_empty() {
            return Ok(Self { name: None });
        }
        let key: syn::Ident = input.parse()?;
        if key != "name" {
            return Err(syn::Error::new_spanned(
                key,
                "expected `name = \"...\"`",
            ));
        }
        let _eq: Token![=] = input.parse()?;
        let value: LitStr = input.parse()?;
        Ok(Self { name: Some(value) })
    }
}

/// Whether `ty` is `Result<T>` (single type argument, i.e. `uniserve::Result<T>`).
fn is_uniserve_result(ty: &Type) -> bool {
    let Type::Path(path) = ty else {
        return false;
    };
    let Some(last) = path.path.segments.last() else {
        return false;
    };
    if last.ident != "Result" {
        return false;
    }
    match &last.arguments {
        PathArguments::AngleBracketed(args) => {
            args.args
                .iter()
                .filter(|arg| matches!(arg, GenericArgument::Type(_)))
                .count()
                == 1
        }
        _ => false,
    }
}

/// Whether `ty` is the primitive `str` type.
fn is_str_type(ty: &Type) -> bool {
    matches!(ty, Type::Path(path) if path.path.is_ident("str"))
}

/// Marks a trait as an interface: both packages and base objects implement and register under it,
/// and every call across the module boundary goes through the generated two-sided dispatch.
///
/// The trait keeps its definition. The macro generates:
/// 1. `impl ::uniserve::interface::Interface for dyn Trait` (callee side: `NAME`, `METHODS`,
///    per-method `ACCESS` derived from `&self` / `&mut self`, and `dispatch`);
/// 2. `impl Trait for ::uniserve::interface::Proxy<dyn Trait>` (caller side: encodes each call's
///    arguments, crosses the unified object boundary with the receiver handle, and decodes the
///    result).
#[proc_macro_attribute]
pub fn interface(arguments: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(arguments as InterfaceArgs);
    let item = parse_macro_input!(item as ItemTrait);
    let name = &item.ident;
    let text = args
        .name
        .map(|lit| lit.value())
        .unwrap_or_else(|| name.to_string());

    let mut arms = Vec::new();
    let mut methods = Vec::new();
    let mut accesses = Vec::new();
    let mut proxy_methods = Vec::new();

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

        let receiver_access = match method.sig.inputs.first() {
            Some(FnArg::Receiver(receiver)) if receiver.mutability.is_some() => {
                quote!(::uniserve::interface::Access::Write)
            }
            _ => quote!(::uniserve::interface::Access::Read),
        };
        accesses.push(receiver_access);

        let mut owned = Vec::new();
        let mut names = Vec::new();
        let mut passed = Vec::new();
        let mut proxy_params = Vec::new();
        let mut proxy_args = Vec::new();

        for (position, argument) in method.sig.inputs.iter().enumerate() {
            match argument {
                FnArg::Receiver(receiver) => {
                    proxy_params.push(quote!(#receiver));
                }
                FnArg::Typed(argument) => {
                    let local = format_ident!("argument_{position}");
                    let ty = &argument.ty;
                    proxy_params.push(quote!(#local: #ty));
                    proxy_args.push(quote!(#local));

                    match &**ty {
                        Type::Reference(reference) => {
                            let inner = &reference.elem;
                            match &**inner {
                                Type::Slice(slice) => {
                                    let element = &slice.elem;
                                    owned.push(quote!(::std::vec::Vec<#element>));
                                }
                                other if is_str_type(other) => {
                                    owned.push(quote!(::std::string::String));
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
            }
        }

        let returns_result = match &method.sig.output {
            ReturnType::Type(_, ty) => is_uniserve_result(ty),
            ReturnType::Default => false,
        };

        let call = if returns_result {
            quote! {
                #[allow(unused_mut)]
                let (#(mut #names,)*): (#(#owned,)*) = ::uniserve::abi::decode(input)?;
                let result = implementation.#ident(#(#passed),*)?;
            }
        } else {
            quote! {
                #[allow(unused_mut)]
                let (#(mut #names,)*): (#(#owned,)*) = ::uniserve::abi::decode(input)?;
                let result = implementation.#ident(#(#passed),*);
            }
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

        let ret = &method.sig.output;
        let proxy_body = match &method.sig.output {
            ReturnType::Default => quote! {
                ::uniserve::interface::proxy_unit::<dyn #name, _>(
                    self.handle(),
                    #index,
                    &(#(#proxy_args,)*),
                )
            },
            ReturnType::Type(..) if returns_result => quote! {
                ::uniserve::interface::proxy_result::<dyn #name, _, _>(
                    self.handle(),
                    #index,
                    &(#(#proxy_args,)*),
                )
            },
            ReturnType::Type(..) => quote! {
                ::uniserve::interface::proxy_value::<dyn #name, _, _>(
                    self.handle(),
                    #index,
                    &(#(#proxy_args,)*),
                )
            },
        };

        proxy_methods.push(quote! {
            fn #ident(#(#proxy_params),*) #ret {
                #proxy_body
            }
        });
    }

    quote! {
        #item

        impl ::uniserve::interface::Interface for dyn #name {
            const NAME: &'static str = #text;
            const METHODS: &'static [&'static str] = &[#(#methods),*];
            const ACCESS: &'static [::uniserve::interface::Access] = &[#(#accesses),*];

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

        impl #name for ::uniserve::interface::Proxy<dyn #name> {
            #(#proxy_methods)*
        }
    }
    .into()
}

/// Derives [`Contexts`](../uniserve/model/trait.Contexts.html) for a struct whose fields are the
/// contexts of one request, so the base reads each declaration by its field's name.
#[proc_macro_derive(Contexts)]
pub fn contexts(item: TokenStream) -> TokenStream {
    let item = parse_macro_input!(item as DeriveInput);
    let name = &item.ident;

    let Data::Struct(data) = &item.data else {
        return syn::Error::new_spanned(name, "a request's contexts are a struct of them")
            .to_compile_error()
            .into();
    };
    let Fields::Named(fields) = &data.fields else {
        return syn::Error::new_spanned(name, "a request's contexts are each named")
            .to_compile_error()
            .into();
    };

    let fields = fields.named.iter().filter_map(|field| field.ident.as_ref());
    let names = fields.clone().map(|field| field.to_string());

    quote! {
        impl ::uniserve::model::Contexts for #name {
            fn named(&mut self) -> Vec<(&'static str, &mut ::uniserve::context::Context)> {
                vec![#((#names, &mut self.#fields)),*]
            }
        }
    }
    .into()
}
