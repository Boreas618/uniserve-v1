//! The storage a rank holds outside its own process, and the weights it serves from.
//!
//! What an engine would lose by exiting, and that costs time or memory to rebuild, is storage
//! the host's Storage Server retains by descriptor: an engine maps it, a successor of the same
//! scope takes it again, and the server's quota keeps the epochs that map one GPU within one
//! limit. This module is the rank's side of that server.
//!
//! | Module | Holds |
//! | --- | --- |
//! | [`allocation`] | [`Storage`](allocation::Storage): one allocation the rank owns or maps, and the tensor over a window of it that execution lends to a forward |
//! | [`cache`] | [`KvCacheMemory`](cache::KvCacheMemory): the KV cache's planes, pooled page tables and host tier, lent to a causal forward as the blocks of the model's appended context ([`Blocks`](cache::Blocks)) |
//! | [`context`] | The layout of the contexts a model declares, as the base derives it: what backs each one ([`Backing`](context::Backing)) and the fields of an overwritten context's layers |
//! | [`client`] | [`StorageClient`](client::StorageClient): the rank's connection to the Storage Server, the exclusive storages it takes there and its share of each GPU's quota |
//! | [`exclusive`] | [`ExclusiveStorage`](exclusive::ExclusiveStorage): how an owner takes exclusive storage, at the server or local to the process |
//! | [`host_pages`] | [`HostPart`](host_pages::HostPart): a rank's mapping of its part of one host region |
//! | [`division`] | How a GPU's quota is divided when a rank starts: the weights, the runners' regions, the storages sized by request slots, and the cache's units from what remains |
//! | [`graph_pool`] | [`GraphPool`](graph_pool::GraphPool): the runners' regions and the resident pool of one device, mapped at fixed addresses and reserved in the GPU's quota |
//! | [`weights`] | [`WeightStore`](weights::WeightStore): the retained weights of one device, which `nn::WeightLoader` publishes to and maps from |
//! | [`manifest`] | The weights manifest a rank retains beside its weights: each weight's bytes stated as the copy manifest's fields of logical tensors |
//! | [`derive`] | A starting rank's weights derived on its GPU from the copies another epoch retains, by the copy manifest, instead of read from the checkpoint |
//! | [`offload`] | [`HostLayers`](offload::HostLayers): the layer stack a rank's blocks keep in host storage (`weights = "host"`), its weights' host copies and the device slots its layers stream through |
//! | [`reload`] | A second load of a serving model: its order compared with the one that serves, and the load that publishes what changed for an update in place |
//! | [`room`] | [`RoomAsk`](room::RoomAsk): a starting rank's ask for room in its GPU's quota, which the epoch serving beside it gives back, and the figures it asks with |
//! | [`tables`] | [`BlockTables`](tables::BlockTables): the device block table of one rank of a worker group as its worker keeps it on the host, fed by the buffer pool's completions |
//!
//! ## Two kinds of device storage
//!
//! **Retained weights** are read-only and shared: one allocation per weight key and GPU,
//! mapped by every rank and epoch that loads the weight, with small weights packed into shared
//! allocations. A weight tensor is `ops::retained` over the lease of the mapping, so the
//! modules and graphs of a rank hold the mapping, at addresses an update in place keeps while it
//! changes the bytes behind them, until the last of them is gone.
//!
//! **Exclusive storages** are the rank's scope's own: the cache planes, the memory of a buffer
//! pool region, which every epoch that names the region maps writable while the buffer pool
//! keeps the blocks they write apart. Their owner takes them by name and length, resets what was
//! created for it and keeps what exists, and lends windows of them to forwards as
//! `ops::external` tensors.
//!
//! The rank's parts of the buffer pool's host regions are the third kind of storage the server
//! keeps for a rank: host memory of equal units, which the rank maps, registers for device
//! copies and copies to and from.
//!
//! ## What the process maps itself
//!
//! The memory a forward computes in is the process's own and is not retained: one region per
//! runner, which its captured graphs address, and the resident pool, which holds a media rank's
//! buffers. The rank reserves it in the same
//! quota, so the division of a GPU counts it beside the server's storages.

pub(crate) mod allocation;
pub mod client;
pub mod context;
pub(crate) mod convert;
pub(crate) mod derive;
pub mod division;
pub mod exclusive;
pub mod graph_pool;
pub(crate) mod host_pages;
pub(crate) mod manifest;
pub mod offload;
pub mod pool;
pub mod reload;
pub(crate) mod room;
pub mod tables;
pub mod weights;

/// The key `weight` is filed under at the Storage Server, before the GPU that holds a copy is
/// named: the digest of its text, which is every file's identity, the element type, the layout
/// name and the region, and nothing about which kernel reads it.
pub(crate) fn storage_key(weight: &nn::WeightKey) -> storage::Key {
    storage::key::weight(&weight.to_string())
}

/// What the tests of this module's files share.
#[cfg(test)]
mod fixtures {
    use std::path::Path;

    use nn::{FileIdentity, Source};

    /// The identity of the checkpoint file `name` of a Hugging Face snapshot at `directory`: a
    /// snapshot's file is identified by its repository, its commit and its path, so the identity
    /// does not depend on when the file was written, and two calls of one name give one
    /// identity.
    pub(crate) fn identity(directory: &Path, name: &str) -> FileIdentity {
        let snapshot = Source::snapshot(
            "owner/model",
            "0123456789abcdef0123456789abcdef01234567",
            directory.to_path_buf(),
        );

        snapshot.identity(&directory.join(name)).unwrap()
    }
}
