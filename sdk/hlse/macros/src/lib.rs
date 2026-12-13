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
            return Err(syn::Error::new_spanned(key, "expected `name = \"...\"`"));
        }
        let _eq: Token![=] = input.parse()?;
        let value: LitStr = input.parse()?;
        Ok(Self { name: Some(value) })
    }
}

/// Whether `ty` is `Result<T>` (single type argument, i.e. `hlse::Result<T>`).
fn is_hlse_result(ty: &Type) -> bool {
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

/// The view type `T` when `ty` is `Candidates<'s, T>`: a parameter that lends a decision.
fn candidates_view(ty: &Type) -> Option<&Type> {
    let Type::Path(path) = ty else {
        return None;
    };
    let last = path.path.segments.last()?;
    if last.ident != "Candidates" {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    args.args.iter().find_map(|arg| match arg {
        GenericArgument::Type(view) => Some(view),
        _ => None,
    })
}

/// Marks a trait as an interface: both packages and base objects implement and register under it,
/// and every call across the module boundary goes through the generated two-sided dispatch.
///
/// The trait keeps its definition. The macro generates:
/// 1. `impl ::hlse::interface::Interface for dyn Trait` (callee side: `NAME`, `METHODS`,
///    per-method `ACCESS` derived from `&self` / `&mut self`, and `dispatch`);
/// 2. `impl Trait for ::hlse::interface::Proxy<dyn Trait>` (caller side: encodes each call's
///    arguments, crosses the unified object boundary with the receiver handle, and decodes the
///    result).
///
/// A decision interface, one with a method that takes `Candidates<'s, T>`, is the base's decision
/// lent to a package (`hlse::decision`), and for it the macro generates instead:
/// 1. in `dispatch`, a decision of the package's own: the candidates' views decode as `Vec<T>`,
///    are lent under a fresh `Brand` and passed as `Candidates`, and the picks the method returns
///    are encoded as positions (`hlse::interface::Answer::encode`);
/// 2. `impl Trait for ::hlse::interface::Stub<'_, dyn Trait, E>`, the host's implementation:
///    it splits each `Candidates` it is lent, encodes the views in the order lent, calls the
///    package's implementation, and decodes the positions answered into the picks it split,
///    refusing a position out of range or named twice (`Answer::decode`). The method's lifetime
///    parameter brands its candidates and its answer.
///
/// No `Proxy` implementation is generated for a decision interface: no base object decides.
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
    let mut method_consts = Vec::new();
    let mut accesses = Vec::new();
    let mut proxy_methods = Vec::new();
    let mut stub_methods = Vec::new();
    let mut decides = false;
    let vis = &item.vis;
    let checkpointable = item.supertraits.iter().any(|bound| {
        matches!(
            bound,
            syn::TypeParamBound::Trait(trait_bound)
                if trait_bound
                    .path
                    .segments
                    .last()
                    .is_some_and(|segment| segment.ident == "Checkpointable")
        )
    });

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
        let const_ident = format_ident!("{}", ident.to_string().to_ascii_uppercase());
        methods.push(ident.to_string());
        method_consts.push(quote! {
            #vis const #const_ident: u32 = #index;
        });

        let receiver_access = match method.sig.inputs.first() {
            Some(FnArg::Receiver(receiver)) if receiver.mutability.is_some() => {
                quote!(::hlse::interface::Access::Write)
            }
            _ => quote!(::hlse::interface::Access::Read),
        };
        accesses.push(receiver_access);

        let mut owned = Vec::new();
        let mut bindings = Vec::new();
        let mut passed = Vec::new();
        let mut proxy_params = Vec::new();
        let mut proxy_args = Vec::new();
        // The parameters that lend candidates, and what the stub sends for each parameter.
        let mut lent = Vec::new();
        let mut sent = Vec::new();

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

                    if let Some(view) = candidates_view(ty) {
                        let picks = format_ident!("lent_{position}");
                        let views = format_ident!("views_{position}");
                        owned.push(quote!(::std::vec::Vec<#view>));
                        passed.push(quote!(#local));
                        bindings.push(quote!(#local));
                        lent.push((local, picks, views.clone()));
                        sent.push(quote!(&#views));
                        continue;
                    }
                    sent.push(quote!(&#local));

                    let mut mutable = false;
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
                                Some(_) => {
                                    mutable = true;
                                    quote!(&mut #local)
                                }
                                None => quote!(&#local),
                            });
                        }
                        other => {
                            owned.push(quote!(#other));
                            passed.push(quote!(#local));
                        }
                    }
                    bindings.push(if mutable {
                        quote!(mut #local)
                    } else {
                        quote!(#local)
                    });
                }
            }
        }

        let returns_result = match &method.sig.output {
            ReturnType::Type(_, ty) => is_hlse_result(ty),
            ReturnType::Default => false,
        };

        let decision = !lent.is_empty();
        decides |= decision;

        let call = if decision {
            let lent_locals = lent.iter().map(|(local, _, _)| local);
            quote! {
                let (#(#bindings,)*): (#(#owned,)*) = ::hlse::abi::decode(input)?;
                // The views lent across the boundary are this instance's decision: the
                // implementation chooses among them, and its picks cross back as positions.
                let result = ::hlse::decision::Brand::new(|brand| {
                    #(let #lent_locals = brand.candidates(#lent_locals);)*
                    let answer = implementation.#ident(#(#passed),*);
                    ::hlse::interface::Answer::encode(answer, &brand)
                });
            }
        } else if returns_result {
            quote! {
                let (#(#bindings,)*): (#(#owned,)*) = ::hlse::abi::decode(input)?;
                let result = implementation.#ident(#(#passed),*)?;
            }
        } else {
            quote! {
                let (#(#bindings,)*): (#(#owned,)*) = ::hlse::abi::decode(input)?;
                let result = implementation.#ident(#(#passed),*);
            }
        };

        let output = match &method.sig.output {
            ReturnType::Default => quote!(::hlse::interface::output(&())),
            ReturnType::Type(..) => quote!(::hlse::interface::output(&result)),
        };

        arms.push(quote! {
            Self::#const_ident => {
                #call
                #output
            }
        });

        let ret = &method.sig.output;
        let proxy_body = match &method.sig.output {
            ReturnType::Default => quote! {
                ::hlse::interface::proxy_unit::<dyn #name, _>(
                    self.handle(),
                    #index,
                    &(#(#proxy_args,)*),
                )
            },
            ReturnType::Type(..) if returns_result => quote! {
                ::hlse::interface::proxy_result::<dyn #name, _, _>(
                    self.handle(),
                    #index,
                    &(#(#proxy_args,)*),
                )
            },
            ReturnType::Type(..) => quote! {
                ::hlse::interface::proxy_value::<dyn #name, _, _>(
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

        let generics = &method.sig.generics;
        let stub_body = if decision {
            let Some(brand) = generics.lifetimes().next().map(|param| &param.lifetime) else {
                return syn::Error::new_spanned(
                    &method.sig,
                    "a decision method names the lifetime that brands its candidates",
                )
                .to_compile_error()
                .into();
            };
            let ReturnType::Type(_, answer) = &method.sig.output else {
                return syn::Error::new_spanned(&method.sig, "a decision method answers")
                    .to_compile_error()
                    .into();
            };
            let splits = lent.iter().map(|(local, picks, views)| {
                quote! {
                    let (#picks, #views): (::std::vec::Vec<_>, ::std::vec::Vec<_>) = #local
                        .split()
                        .into_iter()
                        .map(|(pick, view)| (::std::option::Option::Some(pick), view))
                        .unzip();
                }
            });
            let tables = lent.iter().map(|(_, picks, _)| picks);
            quote! {
                // The candidates cross as their views in the order lent; the answer comes back
                // as positions into them, each turned back into the pick split here once.
                #(#splits)*
                let ::std::option::Option::Some(wire) = self
                    .invoke::<_, <#answer as ::hlse::interface::Answer<#brand>>::Wire>(
                        #index,
                        &(#(#sent,)*),
                    )
                else {
                    return ::std::default::Default::default();
                };
                let mut lent = (#(#tables,)*);
                match <#answer as ::hlse::interface::Answer<#brand>>::decode(wire, &mut lent) {
                    ::std::result::Result::Ok(answer) => answer,
                    ::std::result::Result::Err(error) => {
                        self.fail(::std::convert::From::from(error));
                        ::std::default::Default::default()
                    }
                }
            }
        } else {
            quote! {
                self.invoke(#index, &(#(#sent,)*)).unwrap_or_default()
            }
        };
        stub_methods.push(quote! {
            fn #ident #generics (#(#proxy_params),*) #ret {
                #stub_body
            }
        });
    }

    let checkpointable_impl = if checkpointable {
        let save_index = methods.len() as u32;
        let restore_index = save_index + 1;
        methods.push("save".to_owned());
        methods.push("restore".to_owned());
        method_consts.push(quote! {
            #vis const SAVE: u32 = #save_index;
            #vis const RESTORE: u32 = #restore_index;
        });
        accesses.push(quote!(::hlse::interface::Access::Write));
        accesses.push(quote!(::hlse::interface::Access::Write));
        arms.push(quote! {
            Self::SAVE => {
                let (): () = ::hlse::abi::decode(input)?;
                let result = ::hlse::Checkpointable::save(implementation);
                ::hlse::interface::output(&result)
            }
        });
        arms.push(quote! {
            Self::RESTORE => {
                let (state,): (::std::vec::Vec<u8>,) = ::hlse::abi::decode(input)?;
                ::hlse::Checkpointable::restore(implementation, state);
                ::hlse::interface::output(&())
            }
        });
        if decides {
            quote! {
                impl<'stub, E> ::hlse::Checkpointable for ::hlse::interface::Stub<'stub, dyn #name, E>
                where
                    E: ::std::convert::From<::hlse::Error>,
                {
                    fn save(&mut self) -> ::std::vec::Vec<u8> {
                        self.invoke(#save_index, &()).unwrap_or_default()
                    }

                    fn restore(&mut self, state: ::std::vec::Vec<u8>) {
                        let _: ::std::option::Option<()> = self.invoke(#restore_index, &(state,));
                    }
                }
            }
        } else {
            quote! {
                impl ::hlse::Checkpointable for ::hlse::interface::Proxy<dyn #name> {
                    fn save(&mut self) -> ::std::vec::Vec<u8> {
                        ::hlse::interface::proxy_value::<dyn #name, _, _>(
                            self.handle(),
                            #save_index,
                            &(),
                        )
                    }

                    fn restore(&mut self, state: ::std::vec::Vec<u8>) {
                        ::hlse::interface::proxy_unit::<dyn #name, _>(
                            self.handle(),
                            #restore_index,
                            &(state,),
                        )
                    }
                }
            }
        }
    } else {
        quote! {}
    };

    // A decision interface is implemented on the host by the stub alone, and by no base object.
    let sides = if decides {
        quote! {
            impl<'stub, E> #name for ::hlse::interface::Stub<'stub, dyn #name, E>
            where
                E: ::std::convert::From<::hlse::Error>,
            {
                #(#stub_methods)*
            }

            #checkpointable_impl
        }
    } else {
        quote! {
            impl #name for ::hlse::interface::Proxy<dyn #name> {
                #(#proxy_methods)*
            }

            #checkpointable_impl
        }
    };

    quote! {
        #item

        impl dyn #name {
            #(#method_consts)*
        }

        impl ::hlse::interface::Interface for dyn #name {
            const NAME: &'static str = #text;
            const METHODS: &'static [&'static str] = &[#(#methods),*];
            const ACCESS: &'static [::hlse::interface::Access] = &[#(#accesses),*];

            fn dispatch(
                implementation: &mut Self,
                method: u32,
                input: &[u8],
            ) -> ::hlse::Result<Vec<u8>> {
                match method {
                    #(#arms)*
                    other => Err(::hlse::interface::unknown(#text, other)),
                }
            }
        }

        #sides
    }
    .into()
}

/// Derives [`Contexts`](../hlse/model/trait.Contexts.html) for a struct whose fields are the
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
        impl ::hlse::model::Contexts for #name {
            fn named(&mut self) -> Vec<(&'static str, &mut ::hlse::context::Context)> {
                vec![#((#names, &mut self.#fields)),*]
            }
        }
    }
    .into()
}
