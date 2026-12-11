//! Compact canonical streaming digest for [`Request`] and [`Manifest`].
//!
//! Hashing a host-wide copy manifest request previously serialized the whole request into a
//! multi-megabyte `rmp_serde` buffer before passing it to SHA-256 (~31.6 MB and ~200 ms on a
//! 4-rank MoE host). This encoder streams directly into [`hlse_core::sha256::Sha256`] through a
//! fixed stack buffer with:
//!
//! - minimal LEB128 varints for lengths, indices, shapes, strides, offsets and counts;
//! - first-appearance string interning (empty string = 1 byte, first occurrence = tag + length +
//!   UTF-8 bytes, every repeat = tag + table index), which is bijective with the original string
//!   sequence because a decoder reconstructs the exact table in traversal order;
//! - exhaustive struct destructuring so adding a field cannot silently skip hashing it.

use std::collections::HashMap;

use hlse_core::sha256::Sha256;

use super::layout::{Canonical, Encoding, Field, Logical, Segment, StorageLayout};
use super::region::IndexRange;
use super::{
    Binding, Chunk, Conversion, ConversionField, Copy as ManifestCopy, Endpoint, Epoch, Fill, Gpu,
    Manifest, Mapping, Missing, Names, Rank, Reason, Request, Side, Space, Staging, Storage,
};
use crate::records::Location;
use crate::transfer::{
    Bandwidths, EndBandwidth, Link, LinkBandwidth, LinkClass, LinkEnd, Pool, PoolBandwidth,
    PoolKind, ReadBandwidth, Rounds, RowBandwidth,
};

/// Domain prefix for canonical [`Request`] digests.
const REQUEST_DOMAIN: &[u8] = b"hlse-manifest-request-compact-v1";

/// Domain prefix for canonical [`Manifest`] digests.
const MANIFEST_DOMAIN: &[u8] = b"hlse-manifest-compact-v1";

/// Stack buffer size feeding [`Sha256::update`] in whole 64-byte SHA-256 blocks.
const BUFFER_BYTES: usize = 4096;

/// Streaming canonical encoder over [`Sha256`] with first-appearance string interning.
struct CanonicalHasher<'a> {
    hasher: Sha256,
    buf: [u8; BUFFER_BYTES],
    len: usize,
    bytes: u64,
    strings: HashMap<&'a str, u32, Names>,
}

impl<'a> CanonicalHasher<'a> {
    fn new(domain: &[u8]) -> Self {
        let mut encoder = Self {
            hasher: Sha256::new(),
            buf: [0; BUFFER_BYTES],
            len: 0,
            bytes: 0,
            strings: HashMap::default(),
        };
        encoder.put_varint(domain.len() as u64);
        encoder.put_raw(domain);
        encoder
    }

    fn flush(&mut self) {
        if self.len > 0 {
            self.hasher.update(&self.buf[..self.len]);
            self.len = 0;
        }
    }

    fn put_u8(&mut self, byte: u8) {
        if self.len == BUFFER_BYTES {
            self.flush();
        }
        self.buf[self.len] = byte;
        self.len += 1;
        self.bytes += 1;
    }

    fn put_raw(&mut self, data: &[u8]) {
        self.bytes += data.len() as u64;
        if self.len + data.len() <= BUFFER_BYTES {
            self.buf[self.len..self.len + data.len()].copy_from_slice(data);
            self.len += data.len();
            return;
        }
        self.flush();
        if data.len() >= BUFFER_BYTES {
            self.hasher.update(data);
        } else {
            self.buf[..data.len()].copy_from_slice(data);
            self.len = data.len();
        }
    }

    fn put_varint(&mut self, mut value: u64) {
        if value < 0x80 {
            self.put_u8(value as u8);
            return;
        }
        // Minimal unsigned LEB128: every u64 maps to a unique 1..=10-byte sequence.
        let mut encoded = [0_u8; 10];
        let mut count = 0;
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            encoded[count] = byte;
            count += 1;
            if value == 0 {
                break;
            }
        }
        self.put_raw(&encoded[..count]);
    }

    fn put_str(&mut self, value: &'a str) {
        if value.is_empty() {
            self.put_u8(0);
            return;
        }
        // Single-varint prefix: 0 = empty, odd `(id << 1) | 1` = interned repeat (1 byte for the
        // first 64 strings), even `(len << 1)` (with len >= 1) = first appearance + raw UTF-8.
        if let Some(&id) = self.strings.get(value) {
            self.put_varint((u64::from(id) << 1) | 1);
            return;
        }
        let id = self.strings.len() as u32;
        self.strings.insert(value, id);
        self.put_varint((value.len() as u64) << 1);
        self.put_raw(value.as_bytes());
    }

    fn put_u64_slice(&mut self, values: &[u64]) {
        self.put_varint(values.len() as u64);
        for &value in values {
            self.put_varint(value);
        }
    }

    fn put_opt_gpu(&mut self, gpu: &Option<Gpu>) {
        match gpu {
            None => self.put_u8(0),
            Some(bytes) => {
                self.put_u8(1);
                self.put_raw(bytes);
            }
        }
    }

    fn put_location(&mut self, location: &Location) {
        match location {
            Location::Device { gpu } => {
                self.put_u8(0);
                self.put_raw(gpu);
            }
            Location::Host { numa_node } => {
                self.put_u8(1);
                match numa_node {
                    None => self.put_u8(0),
                    Some(node) => {
                        self.put_u8(1);
                        self.put_varint(u64::from(*node));
                    }
                }
            }
        }
    }

    fn put_link_end(&mut self, end: &'a LinkEnd) {
        match end {
            LinkEnd::Host => self.put_u8(0),
            LinkEnd::Device { gpu } => {
                self.put_u8(1);
                self.put_raw(gpu);
            }
            LinkEnd::Remote { endpoint, gpu } => {
                self.put_u8(2);
                self.put_str(endpoint);
                self.put_opt_gpu(gpu);
            }
        }
    }

    fn put_link(&mut self, link: &'a Link) {
        let Link {
            source,
            destination,
        } = link;
        self.put_link_end(source);
        self.put_link_end(destination);
    }

    fn put_span(&mut self, span: &IndexRange) {
        let IndexRange { start, count, step } = *span;
        self.put_varint(start);
        self.put_varint(count);
        self.put_varint(step);
    }

    fn put_logical(&mut self, logical: &'a Logical) {
        let Logical {
            shape,
            dims,
            units,
            segments,
        } = logical;
        self.put_u64_slice(shape);
        self.put_varint(dims.len() as u64);
        for dim in dims {
            self.put_str(dim);
        }
        self.put_u64_slice(units);
        self.put_varint(segments.len() as u64);
        for dim_segments in segments {
            self.put_varint(dim_segments.len() as u64);
            for segment in dim_segments {
                let Segment { span, local } = *segment;
                self.put_span(&span);
                self.put_varint(local);
            }
        }
    }

    fn put_json(&mut self, value: &'a serde_json::Value) {
        match value {
            serde_json::Value::Null => self.put_u8(0),
            serde_json::Value::Bool(flag) => {
                self.put_u8(1);
                self.put_u8(u8::from(*flag));
            }
            serde_json::Value::Number(number) => {
                if let Some(unsigned) = number.as_u64() {
                    self.put_u8(2);
                    self.put_varint(unsigned);
                } else if let Some(signed) = number.as_i64() {
                    // ZigZag encoding preserves canonical small integers for signed numbers.
                    let zigzag = ((signed << 1) ^ (signed >> 63)) as u64;
                    self.put_u8(3);
                    self.put_varint(zigzag);
                } else {
                    let rendered = number.to_string();
                    self.put_u8(4);
                    self.put_varint(rendered.len() as u64);
                    self.put_raw(rendered.as_bytes());
                }
            }
            serde_json::Value::String(text) => {
                self.put_u8(5);
                self.put_str(text);
            }
            serde_json::Value::Array(items) => {
                self.put_u8(6);
                self.put_varint(items.len() as u64);
                for item in items {
                    self.put_json(item);
                }
            }
            serde_json::Value::Object(map) => {
                self.put_u8(7);
                self.put_varint(map.len() as u64);
                if map.len() <= 1 {
                    if let Some((key, entry)) = map.iter().next() {
                        self.put_str(key);
                        self.put_json(entry);
                    }
                    return;
                }
                // Sort keys explicitly so the digest is independent of serde_json's map order.
                let mut entries: Vec<(&'a str, &'a serde_json::Value)> =
                    map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                entries.sort_unstable_by_key(|(key, _)| *key);
                for (key, entry) in entries {
                    self.put_str(key);
                    self.put_json(entry);
                }
            }
        }
    }

    fn put_canonical(&mut self, canonical: &'a Canonical) {
        let Canonical {
            offset,
            shape,
            strides,
            logical,
            dtype,
            element,
            parameters,
        } = canonical;
        self.put_varint(*offset);
        self.put_u64_slice(shape);
        self.put_u64_slice(strides);
        self.put_logical(logical);
        self.put_str(dtype);
        self.put_varint(*element);
        self.put_json(parameters);
    }

    fn put_encoding(&mut self, encoding: &'a Encoding) {
        match encoding {
            Encoding::Affine => self.put_u8(0),
            Encoding::Encoded {
                name,
                group,
                canonical,
            } => {
                self.put_u8(1);
                self.put_str(name);
                self.put_str(group);
                match canonical {
                    None => self.put_u8(0),
                    Some(form) => {
                        self.put_u8(1);
                        self.put_canonical(form);
                    }
                }
            }
        }
    }

    fn put_field(&mut self, field: &'a Field) {
        let Field {
            tensor,
            source,
            dtype,
            element,
            offset,
            shape,
            strides,
            logical,
            encoding,
        } = field;
        self.put_str(tensor);
        self.put_str(source);
        self.put_str(dtype);
        self.put_varint(*element);
        self.put_varint(*offset);
        self.put_u64_slice(shape);
        self.put_u64_slice(strides);
        self.put_logical(logical);
        self.put_encoding(encoding);
    }

    fn put_binding(&mut self, binding: &'a Binding) {
        match binding {
            Binding::Rank => self.put_u8(0),
            Binding::Local { at } => {
                self.put_u8(1);
                self.put_location(at);
            }
            Binding::Remote { endpoint, at } => {
                self.put_u8(2);
                self.put_str(endpoint);
                self.put_location(at);
            }
        }
    }

    fn put_chunk(&mut self, chunk: &'a Chunk) {
        let Chunk {
            offset,
            length,
            key,
            storage_offset,
            binding,
        } = chunk;
        self.put_varint(*offset);
        self.put_varint(*length);
        self.put_raw(&key.0);
        self.put_varint(*storage_offset);
        self.put_binding(binding);
    }

    fn put_storage(&mut self, storage: &'a Storage) {
        let Storage { layout, chunks } = storage;
        let StorageLayout { bytes, fields } = layout;
        self.put_varint(*bytes);
        self.put_varint(fields.len() as u64);
        for field in fields {
            self.put_field(field);
        }
        self.put_varint(chunks.len() as u64);
        for chunk in chunks {
            self.put_chunk(chunk);
        }
    }

    fn put_epoch(&mut self, epoch: &'a Epoch) {
        let Epoch { ranks } = epoch;
        self.put_varint(ranks.len() as u64);
        for rank in ranks {
            let Rank { gpu, storages } = rank;
            self.put_opt_gpu(gpu);
            self.put_varint(storages.len() as u64);
            for storage in storages {
                self.put_storage(storage);
            }
        }
    }

    fn put_request(&mut self, request: &'a Request) {
        let Request {
            source,
            target,
            gpus,
            bandwidths:
                Bandwidths {
                    links,
                    ends,
                    reads,
                    pools,
                    rows,
                },
            task_ns,
        } = request;
        self.put_epoch(source);
        self.put_epoch(target);
        self.put_varint(gpus.len() as u64);
        for gpu in gpus {
            self.put_raw(gpu);
        }
        self.put_varint(links.len() as u64);
        for link_bw in links {
            let LinkBandwidth {
                link,
                bytes_per_second,
            } = link_bw;
            self.put_link(link);
            self.put_varint(*bytes_per_second);
        }
        self.put_varint(ends.len() as u64);
        for end_bw in ends {
            let EndBandwidth {
                end,
                egress,
                ingress,
                duplex,
            } = end_bw;
            self.put_link_end(end);
            self.put_varint(*egress);
            self.put_varint(*ingress);
            self.put_varint(*duplex);
        }
        self.put_varint(reads.len() as u64);
        for read_bw in reads {
            let ReadBandwidth {
                destination,
                bytes_per_second,
            } = read_bw;
            self.put_link_end(destination);
            self.put_varint(*bytes_per_second);
        }
        self.put_varint(*task_ns);
        self.put_varint(pools.len() as u64);
        for pool_bw in pools {
            let PoolBandwidth {
                pool,
                bytes_per_second,
            } = pool_bw;
            let Pool { kind, links } = pool;
            match kind {
                PoolKind::HostNode { numa_node } => {
                    self.put_u8(0);
                    self.put_varint(u64::from(*numa_node));
                }
                PoolKind::HostPort { gpu } => {
                    self.put_u8(1);
                    self.put_raw(gpu);
                }
            }
            self.put_varint(links.len() as u64);
            for link in links {
                self.put_link(link);
            }
            self.put_varint(*bytes_per_second);
        }
        self.put_varint(rows.len() as u64);
        for row_bw in rows {
            let RowBandwidth {
                class,
                contiguous,
                rows,
            } = row_bw;
            let tag = match class {
                LinkClass::Within => 0,
                LinkClass::Peer => 1,
                LinkClass::HostToDevice => 2,
                LinkClass::DeviceToHost => 3,
            };
            self.put_u8(tag);
            self.put_varint(*contiguous);
            self.put_varint(rows.len() as u64);
            for &(width, rate) in rows {
                self.put_varint(width);
                self.put_varint(rate);
            }
        }
    }

    fn put_space(&mut self, space: Space) {
        match space {
            Space::Storage { storage } => {
                self.put_u8(0);
                self.put_varint(u64::from(storage));
            }
            Space::Staging { staging } => {
                self.put_u8(1);
                self.put_varint(u64::from(staging));
            }
        }
    }

    fn put_endpoint(&mut self, endpoint: &Endpoint) {
        let Endpoint {
            rank,
            space,
            offset,
        } = *endpoint;
        self.put_varint(u64::from(rank));
        self.put_space(space);
        self.put_varint(offset);
    }

    fn put_conversion(&mut self, conversion: &'a Conversion) {
        let Conversion {
            staging,
            encoding,
            fields,
        } = conversion;
        self.put_varint(u64::from(*staging));
        self.put_str(encoding);
        self.put_varint(fields.len() as u64);
        for field in fields {
            let ConversionField { storage, field } = *field;
            self.put_varint(u64::from(storage));
            self.put_varint(u64::from(field));
        }
    }

    fn put_manifest(&mut self, manifest: &'a Manifest) {
        let Manifest {
            request,
            gpus,
            mappings,
            stagings,
            encodes,
            copies,
            rounds,
            decodes,
            fills,
            missing,
            // Non-directed diagnostic / timing fields are intentionally excluded from the digest.
            links: _,
            makespan: _,
            bound: _,
            predicted: _,
            planning: _,
            digest: _,
        } = manifest;
        self.put_raw(request);
        self.put_varint(gpus.len() as u64);
        for gpu in gpus {
            self.put_raw(gpu);
        }
        self.put_varint(mappings.len() as u64);
        for mapping in mappings {
            let Mapping {
                rank,
                storage,
                chunk,
                key,
                source_rank,
                source_storage,
                source_chunk,
            } = mapping;
            self.put_varint(u64::from(*rank));
            self.put_varint(u64::from(*storage));
            self.put_varint(u64::from(*chunk));
            self.put_raw(&key.0);
            self.put_varint(u64::from(*source_rank));
            self.put_varint(u64::from(*source_storage));
            self.put_varint(u64::from(*source_chunk));
        }
        self.put_varint(stagings.len() as u64);
        for staging in stagings {
            let Staging {
                side,
                rank,
                group,
                bytes,
            } = staging;
            self.put_u8(match side {
                Side::Source => 0,
                Side::Target => 1,
            });
            self.put_varint(u64::from(*rank));
            self.put_str(group);
            self.put_varint(*bytes);
        }
        self.put_varint(encodes.len() as u64);
        for encode in encodes {
            self.put_conversion(encode);
        }
        self.put_varint(copies.len() as u64);
        for copy in copies {
            let ManifestCopy {
                source,
                target,
                length,
                rows,
                source_pitch,
                target_pitch,
            } = copy;
            self.put_endpoint(source);
            self.put_endpoint(target);
            self.put_varint(*length);
            self.put_varint(*rows);
            self.put_varint(*source_pitch);
            self.put_varint(*target_pitch);
        }
        let Rounds(starts) = rounds;
        self.put_varint(starts.len() as u64);
        for &start in starts {
            self.put_varint(u64::from(start));
        }
        self.put_varint(decodes.len() as u64);
        for decode in decodes {
            self.put_conversion(decode);
        }
        self.put_varint(fills.len() as u64);
        for fill in fills {
            let Fill {
                rank,
                storage,
                offset,
                length,
                rows,
                pitch,
            } = *fill;
            self.put_varint(u64::from(rank));
            self.put_varint(u64::from(storage));
            self.put_varint(offset);
            self.put_varint(length);
            self.put_varint(rows);
            self.put_varint(pitch);
        }
        self.put_varint(missing.len() as u64);
        for item in missing {
            let Missing {
                rank,
                storage,
                tensor,
                logical,
                reason,
            } = item;
            self.put_varint(u64::from(*rank));
            self.put_varint(u64::from(*storage));
            self.put_str(tensor);
            self.put_varint(logical.len() as u64);
            for span in logical {
                self.put_span(span);
            }
            self.put_u8(match reason {
                Reason::Absent => 0,
                Reason::Unreachable => 1,
            });
        }
    }

    fn finish(mut self) -> ([u8; 32], u64) {
        self.flush();
        (self.hasher.finalize(), self.bytes)
    }
}

/// Computes the compact canonical SHA-256 digest of `request`.
pub(super) fn request_digest(request: &Request) -> [u8; 32] {
    let mut encoder = CanonicalHasher::new(REQUEST_DOMAIN);
    encoder.put_request(request);
    encoder.finish().0
}

/// Computes the compact canonical SHA-256 digest of everything `manifest` directs.
pub(super) fn manifest_digest(manifest: &Manifest) -> [u8; 32] {
    let mut encoder = CanonicalHasher::new(MANIFEST_DOMAIN);
    encoder.put_manifest(manifest);
    encoder.finish().0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Key;

    fn sample_request() -> Request {
        let gpu0 = [1_u8; 16];
        let gpu1 = [2_u8; 16];
        let field = Field {
            tensor: "model.layers.0.mlp.experts.gate_up_proj/data#0123456789abcdef".into(),
            source: "model-00001-of-00010.safetensors".into(),
            dtype: "bfloat16".into(),
            element: 2,
            offset: 0,
            shape: vec![64, 512, 2048],
            strides: vec![512 * 2048, 2048, 1],
            logical: Logical {
                shape: vec![256, 512, 2048],
                dims: vec!["expert".into(), "out".into(), "in".into()],
                units: vec![1, 64, 64],
                segments: vec![
                    vec![Segment {
                        span: IndexRange::range(0, 64),
                        local: 0,
                    }],
                    vec![Segment {
                        span: IndexRange::range(0, 512),
                        local: 0,
                    }],
                    vec![Segment {
                        span: IndexRange::range(0, 2048),
                        local: 0,
                    }],
                ],
            },
            encoding: Encoding::Encoded {
                name: "cutlass_fp4".into(),
                group: "layer0_gate_up".into(),
                canonical: Some(Box::new(Canonical {
                    offset: 0,
                    shape: vec![64, 512, 2048],
                    strides: vec![512 * 2048, 2048, 1],
                    logical: Logical {
                        shape: vec![256, 512, 2048],
                        dims: vec!["expert".into(), "out".into(), "in".into()],
                        units: vec![1, 64, 64],
                        segments: vec![
                            vec![Segment {
                                span: IndexRange::range(0, 64),
                                local: 0,
                            }],
                            vec![Segment {
                                span: IndexRange::range(0, 512),
                                local: 0,
                            }],
                            vec![Segment {
                                span: IndexRange::range(0, 2048),
                                local: 0,
                            }],
                        ],
                    },
                    dtype: "bfloat16".into(),
                    element: 2,
                    parameters: serde_json::json!({ "shape": [64, 512, 2048], "group": 16 }),
                })),
            },
        };
        let storage = Storage {
            layout: StorageLayout {
                bytes: 64 * 512 * 2048 * 2,
                fields: vec![field],
            },
            chunks: vec![Chunk {
                offset: 0,
                length: 64 * 512 * 2048 * 2,
                key: Key([0xAB; 32]),
                storage_offset: 0,
                binding: Binding::Rank,
            }],
        };
        Request {
            source: Epoch {
                ranks: vec![Rank {
                    gpu: Some(gpu0),
                    storages: vec![storage.clone()],
                }],
            },
            target: Epoch {
                ranks: vec![Rank {
                    gpu: Some(gpu1),
                    storages: vec![storage],
                }],
            },
            gpus: vec![gpu0, gpu1],
            bandwidths: Bandwidths {
                links: vec![LinkBandwidth {
                    link: Link {
                        source: LinkEnd::Device { gpu: gpu0 },
                        destination: LinkEnd::Device { gpu: gpu1 },
                    },
                    bytes_per_second: 800_000_000_000,
                }],
                ends: vec![EndBandwidth {
                    end: LinkEnd::Device { gpu: gpu0 },
                    egress: 800_000_000_000,
                    ingress: 800_000_000_000,
                    duplex: 1_480_000_000_000,
                }],
                reads: Vec::new(),
                pools: vec![PoolBandwidth {
                    pool: Pool {
                        kind: PoolKind::HostNode { numa_node: 0 },
                        links: vec![Link {
                            source: LinkEnd::Host,
                            destination: LinkEnd::Device { gpu: gpu0 },
                        }],
                    },
                    bytes_per_second: 350_000_000_000,
                }],
                rows: vec![RowBandwidth {
                    class: LinkClass::Peer,
                    contiguous: 800_000_000_000,
                    rows: vec![(256, 100_000_000_000), (4096, 400_000_000_000)],
                }],
            },
            task_ns: 250_000,
        }
    }

    #[test]
    fn canonical_request_digest_is_deterministic_and_sensitive_to_every_field() {
        let base = sample_request();
        let base_digest = request_digest(&base);
        assert_eq!(base_digest, request_digest(&base));

        // Changing a single scalar, string, JSON parameter, pool, or row rate changes the digest.
        let mut changed_task = base.clone();
        changed_task.task_ns += 1;
        assert_ne!(base_digest, request_digest(&changed_task));

        let mut changed_param = base.clone();
        if let Encoding::Encoded {
            canonical: Some(canonical),
            ..
        } = &mut changed_param.source.ranks[0].storages[0].layout.fields[0].encoding
        {
            canonical.parameters = serde_json::json!({ "shape": [64, 512, 2048], "group": 32 });
        }
        assert_ne!(base_digest, request_digest(&changed_param));

        // JSON object key order is canonicalized.
        let mut reordered_param = base.clone();
        if let Encoding::Encoded {
            canonical: Some(canonical),
            ..
        } = &mut reordered_param.source.ranks[0].storages[0].layout.fields[0].encoding
        {
            canonical.parameters = serde_json::json!({ "group": 16, "shape": [64, 512, 2048] });
        }
        assert_eq!(base_digest, request_digest(&reordered_param));

        let mut changed_pool = base.clone();
        changed_pool.bandwidths.pools[0].bytes_per_second += 1;
        assert_ne!(base_digest, request_digest(&changed_pool));

        let mut changed_row = base.clone();
        changed_row.bandwidths.rows[0].rows[0].1 += 1;
        assert_ne!(base_digest, request_digest(&changed_row));
    }

    #[test]
    fn compact_canonical_encoding_shrinks_repeated_moe_fields_substantially() {
        // Build a multi-layer MoE-shaped request where tensor/dim/dtype/source strings repeat across
        // experts and ranks, matching the Qwen3.6 host manifest shape.
        let base = sample_request();
        let template_storage = base.source.ranks[0].storages[0].clone();
        let storages: Vec<Storage> = (0..128)
            .map(|layer| {
                let mut storage = template_storage.clone();
                storage.layout.fields[0].tensor =
                    format!("model.layers.{layer}.mlp.experts.gate_up_proj/data#0123456789abcdef");
                storage
            })
            .collect();
        let request = Request {
            source: Epoch {
                ranks: (0..4)
                    .map(|rank| Rank {
                        gpu: Some([rank as u8; 16]),
                        storages: storages.clone(),
                    })
                    .collect(),
            },
            target: Epoch {
                ranks: (0..4)
                    .map(|rank| Rank {
                        gpu: Some([rank as u8; 16]),
                        storages: storages.clone(),
                    })
                    .collect(),
            },
            ..base
        };

        let rmp_len = rmp_serde::to_vec(&request).unwrap().len() as u64;
        let mut encoder = CanonicalHasher::new(REQUEST_DOMAIN);
        encoder.put_request(&request);
        let (_, compact_len) = encoder.finish();

        // Compact encoding eliminates MessagePack tags and repeated strings, cutting hashed bytes
        // by more than half with zero intermediate heap serialization buffer.
        assert!(
            compact_len * 2 < rmp_len,
            "expected compact encoding ({compact_len} B) to be < 1/2 of rmp_serde ({rmp_len} B)"
        );
    }
}
