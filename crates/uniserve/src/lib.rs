//! The interface crate of UniServe packages.
//!
//! A package is a library crate that implements interfaces and registers its implementations in
//! one `register` function. A deployment is a program: its `main` calls the `register` of the
//! packages it is composed of. The base builds the deployment into one WebAssembly module and
//! runs `main` once in each instance of it.
//!
//! This crate holds what every package is written against:
//!
//! - the one mechanism of the core, [`interface`]: a trait is an interface, an implementation is
//!   registered under a key, and every call to it goes through the base;
//! - the standard interfaces: [`model::Model`], [`schedule::Schedule`], [`runner::Runner`] and
//!   [`handler::Handler`], which the base's loop calls, and [`video::Video`], which a video
//!   model states its pipeline and the rules of its requests through; [`probe::Probe`] and
//!   [`controller::Controller`], which the core's two actions on packages call; and
//!   [`ops::Kernel`] and [`handler::Processor`], which packages call;
//! - the calls a package makes to the base: [`compute`] and [`stats`];
//! - the layer library models are written with: [`tensor`], [`ops`] and [`nn`].
//!
//! Everything the base provides is reached through [`base`], whose functions are the imports of
//! a package's module; [`abi`] states their byte layout and the exports the base calls a
//! package through. Natively (outside a module) this crate holds the types the base and its
//! packages share, and a call to the base fails with [`Error`].

// The handles of base objects (a checkpoint, a compiled module, a graph, a series) are read by
// the base functions, which exist inside a module only.
#![cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]

extern crate self as uniserve;

pub mod abi;
pub mod base;
pub mod checkpoint;
pub mod compute;
pub mod context;
pub mod controller;
pub mod error;
pub mod handler;
pub mod host;
pub mod interface;
pub mod mesh;
pub mod model;
pub mod nn;
pub mod ops;
pub mod options;
pub mod phase;
pub mod prelude;
pub mod probe;
pub mod register;
pub mod request;
pub mod runner;
pub mod schedule;
pub mod speculative;
pub mod stats;
pub mod tensor;
pub mod time;
pub mod video;

pub use error::{Error, Result};
pub use uniserve_macros::{State, interface};
