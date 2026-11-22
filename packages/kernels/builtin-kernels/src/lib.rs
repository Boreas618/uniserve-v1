//! Built-in numerical kernels, safetensors weight loader (`load/safetensors`), and host storage
//! tier (`Tier: host`) compiled into `evoserve-builtins`.

mod attention;
mod core;
mod functional;
mod indexed;
mod load;
mod media;
mod moe;
mod pixels;
mod primitives;
mod progress;
mod quantized;
mod quantized_moe;
mod recurrent;
mod rows;
mod sampling;
mod speculative;
mod tensor;
mod triton;

/// Registers every built-in kernel and the built-in `"host"` storage tier.
pub fn register() {
    load::register();
    primitives::register();
    sampling::register();
    progress::register();
    rows::register();
    media::register();
    pixels::register();
    core::register();
    quantized::register();
    quantized_moe::register();
    tensor::register();
    moe::register();
    recurrent::register();
    attention::register();
    indexed::register();
    functional::register();
    speculative::register();
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::{Path, PathBuf};

    /// Extracts quoted string literals after a pattern like `key: "` within a block.
    fn extract_quoted_field(block: &str, field: &str) -> Option<String> {
        let needle = format!("{field}: \"");
        let start = block.find(&needle)? + needle.len();
        let rest = &block[start..];
        let end = rest.find('"')?;
        Some(rest[..end].to_owned())
    }

    /// Every source file a Rust source block names, by its path in the crate: an
    /// `include_str!("x")` of the crate's `src` directory, `src/x`, and a
    /// `kernel_file!("p", "f")` of its `kernels` directory, `kernels/f`.
    fn extract_sources(block: &str) -> Vec<String> {
        let mut paths: Vec<String> = extract_include_strs(block)
            .into_iter()
            .map(|path| format!("src/{path}"))
            .collect();
        paths.extend(
            extract_kernel_files(block)
                .into_iter()
                .map(|(_, file)| format!("kernels/{file}")),
        );
        paths
    }

    /// Collects every `kernel_file!("path", "file")` in a Rust source block, as `(path, file)`.
    fn extract_kernel_files(block: &str) -> Vec<(String, String)> {
        let mut files = Vec::new();
        let mut cursor = block;
        while let Some(idx) = cursor.find("kernel_file!(") {
            cursor = &cursor[idx + "kernel_file!(".len()..];
            let quoted: Vec<&str> = cursor.split('"').skip(1).step_by(2).take(2).collect();
            if let [path, file] = quoted[..] {
                files.push((path.to_owned(), file.to_owned()));
            }
        }
        files
    }

    /// Collects all `include_str!("...")` paths in a Rust source block.
    fn extract_include_strs(block: &str) -> Vec<String> {
        let mut paths = Vec::new();
        let mut cursor = block;
        while let Some(idx) = cursor.find("include_str!(") {
            cursor = &cursor[idx + "include_str!(".len()..];
            let trimmed = cursor.trim_start();
            if let Some(after_quote) = trimmed.strip_prefix('"')
                && let Some(end) = after_quote.find('"')
            {
                paths.push(after_quote[..end].to_owned());
                cursor = &after_quote[end + 1..];
            }
        }
        paths
    }

    /// The path in the crate of the file a source block places at `<module>.py`, its build
    /// module (`module: "<module>"`).
    fn build_module(block: &str) -> Option<String> {
        let module = block
            .split("module: \"")
            .nth(1)
            .and_then(|rest| rest.split('"').next())
            .unwrap_or("build");
        let placed = format!("{module}.py");
        if let Some((_, file)) = extract_kernel_files(block)
            .into_iter()
            .find(|(path, _)| *path == placed)
        {
            return Some(format!("kernels/{file}"));
        }
        let at = block.find("path: \"build.py\"")?;
        extract_include_strs(&block[at..])
            .into_iter()
            .next()
            .map(|path| format!("src/{path}"))
    }

    /// Resolves `const FOO_FILES: &[File] = &[ ... ];` definitions in a Rust source file.
    fn collect_file_slices(source: &str) -> BTreeMap<String, Vec<String>> {
        let mut map = BTreeMap::new();
        let mut cursor = source;
        while let Some(idx) = cursor.find("const ") {
            cursor = &cursor[idx + "const ".len()..];
            let Some(colon) = cursor.find(':') else {
                break;
            };
            let name = cursor[..colon].trim();
            let rest = &cursor[colon + 1..];
            if rest.trim_start().starts_with("&[File]")
                && let Some(semi) = rest.find("];")
            {
                let body = &rest[..semi + 1];
                map.insert(name.to_owned(), extract_sources(body));
                cursor = &rest[semi + 2..];
            }
        }
        map
    }

    /// Computes C struct byte size and field offsets from a `build.py` JSON-like metadata dict.
    fn parse_build_py_metadata_layout(
        build_py: &str,
    ) -> Result<(usize, usize, Option<usize>), String> {
        // Locate `"signature": { ... }` and `"error_bytes": N` in the build.py source.
        let sig_marker = "\"signature\": {";
        let sig_start = build_py
            .find(sig_marker)
            .ok_or_else(|| "missing `\"signature\": {`".to_owned())?
            + sig_marker.len();
        let sig_rest = &build_py[sig_start..];
        let sig_end = sig_rest
            .find('}')
            .ok_or_else(|| "unterminated `signature` dict".to_owned())?;
        let sig_body = &sig_rest[..sig_end];

        let mut offset = 0usize;
        let mut max_align = 1usize;
        let mut fields = 0usize;
        let mut inline_error = None;

        for line in sig_body.lines() {
            let trimmed = line.trim().trim_end_matches(',');
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((raw_name, raw_ty)) = trimmed.split_once(':') else {
                return Err(format!("malformed signature line `{trimmed}`"));
            };
            let name = raw_name.trim().trim_matches('"');
            let ty = raw_ty.trim().trim_matches('"');
            fields += 1;

            if let Some(inner) = ty.strip_prefix("char[").and_then(|s| s.strip_suffix(']')) {
                let len = inner
                    .parse::<usize>()
                    .map_err(|_| format!("invalid char array length `{ty}`"))?;
                if name == "error" {
                    inline_error = Some(len);
                }
                offset += len;
                continue;
            }

            let base_ty = ty.split_once('=').map_or(ty, |(base, _)| base);
            let (size, align) = if base_ty.starts_with('*') {
                (8, 8)
            } else {
                match base_ty {
                    "i8" | "u8" => (1, 1),
                    "i16" | "u16" => (2, 2),
                    "i32" | "u32" | "fp32" => (4, 4),
                    "i64" | "u64" | "fp64" => (8, 8),
                    other => {
                        return Err(format!("unsupported metadata type `{other}` for `{name}`"));
                    }
                }
            };
            max_align = max_align.max(align);
            let pad = (align - (offset % align)) % align;
            offset += pad + size;
        }

        let error_bytes = if let Some(idx) = build_py.find("\"error_bytes\":") {
            let after = build_py[idx + "\"error_bytes\":".len()..].trim_start();
            let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits
                .parse::<usize>()
                .map_err(|_| format!("invalid error_bytes value `{digits}`"))?
        } else {
            0
        };
        offset += error_bytes;
        let tail_pad = (max_align - (offset % max_align)) % max_align;
        offset += tail_pad;
        Ok((
            fields,
            offset,
            inline_error.or((error_bytes > 0).then_some(error_bytes)),
        ))
    }

    /// Scans every `.rs` file in `packages/builtin-kernels/src/` to verify:
    /// 1. Every `Source::Triton` references an existing `.py` file containing `def <kernel>(`.
    /// 2. Every `Source::Cuda` and `Source::CuteDsl` references existing files and its `build.py`
    ///    either compiles a cubin (`cuda.cubin(`) or writes valid `metadata.json` (`evoserve_launch`)
    ///    whose struct size matches the generated C ABI header.
    /// 3. No `*_SOURCE` constant is dead/unused.
    #[test]
    fn every_builtin_source_has_valid_triton_kernel_or_cuda_metadata() {
        let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let src_dir = crate_dir.join("src");
        let mut rs_files: Vec<PathBuf> = fs::read_dir(&src_dir)
            .expect("read src dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|ext| ext == "rs"))
            .collect();
        rs_files.sort();

        // Collect all source text across the crate to check dead `*_SOURCE` constants.
        let all_sources: Vec<(PathBuf, String)> = rs_files
            .iter()
            .map(|p| (p.clone(), fs::read_to_string(p).expect("read rs file")))
            .collect();
        let combined_source: String = all_sources
            .iter()
            .map(|(_, s)| s.as_str())
            .collect::<Vec<_>>()
            .join("\n");

        let mut triton_checked = 0usize;
        let mut cuda_checked = 0usize;
        let mut cute_dsl_checked = 0usize;

        for (rs_path, text) in &all_sources {
            // Skip scanning this test module itself.
            let scan_text = if rs_path.file_name().is_some_and(|n| n == "lib.rs") {
                text.split("#[cfg(all(test").next().unwrap_or(text)
            } else {
                text.as_str()
            };
            let file_slices = collect_file_slices(scan_text);

            // Check that every `const *_SOURCE: Source` is referenced elsewhere.
            let mut cursor = scan_text;
            while let Some(idx) = cursor.find("_SOURCE: Source") {
                let prefix = &cursor[..idx];
                let const_name_start = prefix
                    .rfind(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .map_or(0, |i| i + 1);
                let const_name = format!("{}_SOURCE", &prefix[const_name_start..]);
                let occurrences = combined_source.matches(&const_name).count();
                assert!(
                    occurrences >= 2,
                    "dead Source constant `{const_name}` in {} (referenced only in definition)",
                    rs_path.display()
                );
                cursor = &cursor[idx + "_SOURCE: Source".len()..];
            }

            // Inspect every `Source::Triton { ... }`, `Source::Cuda { ... }`, `Source::CuteDsl { ... }`.
            for kind in ["Source::Triton", "Source::Cuda", "Source::CuteDsl"] {
                let mut pos = 0usize;
                while let Some(rel) = scan_text[pos..].find(kind) {
                    let start = pos + rel;
                    let after = &scan_text[start..];
                    let Some(open) = after.find('{') else {
                        pos = start + kind.len();
                        continue;
                    };
                    let mut depth = 0usize;
                    let mut end = None;
                    for (offset, ch) in after[open..].char_indices() {
                        match ch {
                            '{' => depth += 1,
                            '}' => {
                                depth -= 1;
                                if depth == 0 {
                                    end = Some(open + offset);
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                    let end = end
                        .unwrap_or_else(|| panic!("unterminated {kind} in {}", rs_path.display()));
                    let block = &after[..=end];
                    pos = start + end + 1;
                    // Skip `macro_rules!` templates whose arguments are metavariables.
                    if block.contains("$file") || block.contains("$path") {
                        continue;
                    }

                    // Resolve embedded file paths directly or through a named `*_FILES` slice.
                    let mut embedded = extract_sources(block);
                    if embedded.is_empty()
                        && let Some(files_idx) = block.find("files:")
                    {
                        let files_rest = block[files_idx + "files:".len()..].trim_start();
                        let ident: String = files_rest
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .collect();
                        if let Some(paths) = file_slices.get(&ident) {
                            embedded.extend(paths.iter().cloned());
                        }
                    }
                    assert!(
                        !embedded.is_empty(),
                        "{kind} in {} has no embedded files:\n{block}",
                        rs_path.display()
                    );

                    let resolved: Vec<PathBuf> = embedded
                        .iter()
                        .map(|rel_path| crate_dir.join(rel_path))
                        .collect();
                    for path in &resolved {
                        assert!(
                            path.exists(),
                            "{kind} in {} references missing file {}",
                            rs_path.display(),
                            path.display()
                        );
                    }

                    match kind {
                        "Source::Triton" => {
                            triton_checked += 1;
                            let Some(kernel) = extract_quoted_field(block, "kernel") else {
                                // `const fn` helper forwarding a `kernel: &'static str` parameter.
                                if block.contains("kernel,") {
                                    continue;
                                }
                                panic!(
                                    "missing `kernel` field in {}:\n{block}",
                                    rs_path.display()
                                );
                            };
                            let def_needle = format!("def {kernel}(");
                            let found = resolved.iter().any(|py_path| {
                                let py_text = fs::read_to_string(py_path).expect("read .py");
                                py_text.contains(&def_needle) && py_text.contains("@triton.jit")
                            });
                            assert!(
                                found,
                                "Triton kernel `{kernel}` (`{def_needle}`) not found in {:?} (declared in {})",
                                resolved,
                                rs_path.display()
                            );
                        }
                        "Source::Cuda" | "Source::CuteDsl" => {
                            if kind == "Source::Cuda" {
                                cuda_checked += 1;
                            } else {
                                cute_dsl_checked += 1;
                            }
                            // The build module is the file the source places at
                            // `build.py` (its `module: "build"`), whatever the package names
                            // its own copy.
                            let build_py_path = build_module(block)
                                .map(|rel_path| crate_dir.join(rel_path))
                                .or_else(|| {
                                    resolved
                                        .iter()
                                        .find(|p| p.file_name().is_some_and(|n| n == "build.py"))
                                        .cloned()
                                })
                                .unwrap_or_else(|| {
                                    panic!(
                                        "{kind} in {} lacks embedded build.py",
                                        rs_path.display()
                                    )
                                });
                            let build_py_path = &build_py_path;
                            let build_py =
                                fs::read_to_string(build_py_path).expect("read build.py");
                            if build_py.contains("cuda.cubin(") {
                                // Cubin builds emit launch metadata through `cuda.cubin(...)`.
                                assert!(
                                    build_py.contains("cuda.Kernel("),
                                    "cubin build {} missing cuda.Kernel descriptor",
                                    build_py_path.display()
                                );
                            } else {
                                assert!(
                                    build_py.contains("metadata.json")
                                        && build_py.contains("\"name\": \"evoserve_launch\""),
                                    "native build {} must write metadata.json with entry `evoserve_launch`",
                                    build_py_path.display()
                                );
                                let (fields, size, error_len) =
                                    parse_build_py_metadata_layout(&build_py).unwrap_or_else(|e| {
                                        panic!(
                                            "invalid metadata layout in {}: {e}",
                                            build_py_path.display()
                                        )
                                    });
                                assert!(
                                    fields > 0 && size > 0,
                                    "empty metadata signature in {}",
                                    build_py_path.display()
                                );
                                assert_eq!(
                                    error_len,
                                    Some(512),
                                    "native metadata in {} must reserve EVOSERVE_MESSAGE (512) error bytes",
                                    build_py_path.display()
                                );
                            }
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }

        assert!(
            triton_checked >= 30,
            "expected >= 30 Source::Triton entries, found {triton_checked}"
        );
        assert!(
            cuda_checked >= 10,
            "expected >= 10 Source::Cuda entries, found {cuda_checked}"
        );
        assert!(
            cute_dsl_checked >= 1,
            "expected >= 1 Source::CuteDsl entry, found {cute_dsl_checked}"
        );
    }

    /// Verifies that every native `build.py` `metadata.json` layout matches the `static_assert`
    /// struct size in the C header that declares its call structure.
    #[test]
    fn cuda_build_py_metadata_sizes_match_c_abi_headers() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .canonicalize()
            .expect("repo root");
        // Each case is a build module, the header declaring its call structure, both by their
        // paths in the repository, and the structure's size.
        let cases = [
            (
                "packages/kernels/builtin-kernels/kernels/attention/trtllm/build.py",
                "packages/kernels/builtin-kernels/kernels/attention/trtllm/paged_attention.h",
                784,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/linear/gemm/build.py",
                "packages/kernels/builtin-kernels/kernels/linear/gemm/gemm.h",
                616,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/linear/mxfp8/build.py",
                "packages/kernels/builtin-kernels/kernels/linear/mxfp8/mxfp8_gemm.h",
                616,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/linear/nvfp4/build.py",
                "packages/kernels/builtin-kernels/kernels/linear/nvfp4/nvfp4_gemm.h",
                600,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/attention/f32/build.py",
                "packages/kernels/builtin-kernels/kernels/attention/dense_attention.h",
                712,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/attention/fa4/build.py",
                "packages/kernels/builtin-kernels/kernels/attention/dense_attention.h",
                712,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/attention/tcgen05/build.py",
                "packages/kernels/builtin-kernels/kernels/attention/tcgen05/sparse_attention.h",
                704,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/conv/build.py",
                "packages/kernels/builtin-kernels/kernels/conv/conv.h",
                728,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/frame/moments/build.py",
                "packages/kernels/builtin-kernels/kernels/frame/moments/moments.h",
                608,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/frame/norm_pad/build.py",
                "packages/kernels/builtin-kernels/kernels/frame/norm_pad/norm_pad.h",
                728,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/moe/sort_build.py",
                "packages/kernels/builtin-kernels/kernels/moe/sort.h",
                648,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/moe/combine_build.py",
                "packages/kernels/builtin-kernels/kernels/moe/combine.h",
                608,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/moe/gate_up_build.py",
                "packages/kernels/builtin-kernels/kernels/moe/gate_up.h",
                680,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/moe/down_build.py",
                "packages/kernels/builtin-kernels/kernels/moe/down.h",
                680,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/moe/nvfp4_gate_up_build.py",
                "packages/kernels/builtin-kernels/kernels/moe/nvfp4_gate_up.h",
                720,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/moe/nvfp4_down_build.py",
                "packages/kernels/builtin-kernels/kernels/moe/nvfp4_down.h",
                696,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/norm/all_reduce_add_rms_norm_build.py",
                "packages/kernels/builtin-kernels/kernels/norm/all_reduce_add_rms_norm.h",
                632,
            ),
            (
                "packages/kernels/builtin-kernels/kernels/collective/all_reduce_argmax_build.py",
                "packages/kernels/builtin-kernels/kernels/collective/all_reduce_argmax.h",
                632,
            ),
        ];

        for (build_rel, header_rel, expected_size) in cases {
            let build_text = fs::read_to_string(repo_root.join(build_rel)).expect("read build.py");
            let (_, computed_size, error_len) = parse_build_py_metadata_layout(&build_text)
                .unwrap_or_else(|e| {
                    panic!("{build_rel}: {e}");
                });
            assert_eq!(
                computed_size, expected_size,
                "{build_rel} metadata struct size mismatch"
            );
            assert_eq!(
                error_len,
                Some(512),
                "{build_rel} error buffer must be 512 bytes"
            );

            let header_text =
                fs::read_to_string(repo_root.join(header_rel)).expect("read C ABI header");
            let size_assert = format!("== {expected_size},");
            assert!(
                header_text.contains(&size_assert),
                "{header_rel} does not assert sizeof == {expected_size}"
            );
        }
    }

    #[test]
    fn helpers_parse_extents_ranges_and_stitch_tables() {
        assert_eq!(
            crate::triton::parse_extents("1,2,2;0,0,0;1,1,1").unwrap(),
            vec![1, 2, 2, 0, 0, 0, 1, 1, 1]
        );
        assert_eq!(
            crate::triton::parse_ranges("0..4,2..6").unwrap(),
            vec![(0, 4), (2, 6)]
        );
        assert_eq!(
            crate::functional::axis_stitch_table(&[(0, 4), (2, 6)], 6),
            vec![
                0, 0, 0, // pos 0 -> tile 0, local 0, seam 0
                0, 1, 0, // pos 1 -> tile 0, local 1, seam 0
                1, 0, 2, // pos 2 -> tile 1, local 0, seam 2
                1, 1, 2, // pos 3 -> tile 1, local 1, seam 2
                1, 2, 0, // pos 4 -> tile 1, local 2, seam 0
                1, 3, 0, // pos 5 -> tile 1, local 3, seam 0
            ]
        );
    }

    #[test]
    fn add_rms_norm_updates_residual_in_place_without_temp_or_copy() {
        use std::sync::{Arc, Mutex};

        use layers::ops::AddRmsNormArgs;
        use evoserve::abi::{self, Argument};
        use evoserve::base::test_objects::{self, Dispatcher};
        use evoserve::interface::{Interface, output};
        use evoserve::kernel::Kernel;
        use evoserve::objects::{DeviceObject, ModuleObject, TensorObject};
        use evoserve::tensor::{DType, Tensor};
        use evoserve::{Error, Result};

        #[derive(Default)]
        struct Log {
            temp_allocs: usize,
            copies: usize,
            launches: Vec<([u64; 3], Vec<Argument>)>,
        }

        struct Mock {
            next_handle: u32,
            shapes: BTreeMap<u32, (Vec<u64>, DType)>,
            log: Arc<Mutex<Log>>,
        }

        impl Dispatcher for Mock {
            fn call(
                &mut self,
                handle: u32,
                interface: &str,
                method: u32,
                input: &[u8],
            ) -> Result<Vec<u8>> {
                let idx = method as usize;
                match interface {
                    "Tensor" => match <dyn TensorObject as Interface>::METHODS.get(idx).copied() {
                        Some("shape") => output(&self.shapes[&handle].0),
                        Some("dtype") => output(&abi::dtype_code(self.shapes[&handle].1)),
                        Some("copy_from") => {
                            self.log.lock().unwrap().copies += 1;
                            output(&())
                        }
                        Some("release") => output(&()),
                        other => Err(Error::new(format!("unexpected Tensor method {other:?}"))),
                    },
                    "Device" => match <dyn DeviceObject as Interface>::METHODS.get(idx).copied() {
                        Some("tensor_new") => {
                            let (shape, dtype_code): (Vec<u64>, u32) = abi::decode(input)?;
                            let dtype = abi::dtype_of(dtype_code)
                                .ok_or_else(|| Error::new("invalid dtype code"))?;
                            let id = self.next_handle;
                            self.next_handle += 1;
                            self.shapes.insert(id, (shape, dtype));
                            output(&id)
                        }
                        Some("tensor_temporary") => {
                            self.log.lock().unwrap().temp_allocs += 1;
                            output(&99_u32)
                        }
                        Some("compile_module") => output(&100_u32),
                        other => Err(Error::new(format!("unexpected Device method {other:?}"))),
                    },
                    "Module" => match <dyn ModuleObject as Interface>::METHODS.get(idx).copied() {
                        Some("launch") => {
                            let (grid, args): ([u64; 3], Vec<Argument>) = abi::decode(input)?;
                            self.log.lock().unwrap().launches.push((grid, args));
                            output(&())
                        }
                        other => Err(Error::new(format!("unexpected Module method {other:?}"))),
                    },
                    other => Err(Error::new(format!("unexpected interface {other}"))),
                }
            }

            fn startup(&mut self, interface: &str) -> Result<u32> {
                // The device is the one service the kernels reach; tensors are numbered from 1.
                match interface {
                    "Device" => Ok(u32::MAX),
                    other => Err(Error::new(format!("unexpected service {other}"))),
                }
            }
        }

        let log = Arc::new(Mutex::new(Log::default()));
        let mock = Mock {
            next_handle: 1,
            shapes: BTreeMap::new(),
            log: Arc::clone(&log),
        };

        let (_, res) = test_objects::scope(Box::new(mock), || {
            let x = Tensor::new(&[4, 128], DType::Bf16);
            let mut residual = Tensor::new(&[4, 128], DType::Bf16);
            let weight = Tensor::new(&[128], DType::Bf16);
            let mut out = Tensor::new(&[4, 128], DType::Bf16);
            crate::core::BuiltinAddRmsNorm.launch(AddRmsNormArgs {
                x: &x,
                residual: &mut residual,
                weight: &weight,
                eps: 1e-6,
                centred: false,
                out: &mut out,
            })
        });
        res.unwrap();

        let recorded = log.lock().unwrap();
        assert_eq!(recorded.temp_allocs, 0, "must not allocate temp residual");
        assert_eq!(recorded.copies, 0, "must not issue CopyStrided back-copy");
        assert_eq!(recorded.launches.len(), 1);
        assert_eq!(recorded.launches[0].0, [4, 1, 1]);
        assert_eq!(
            recorded.launches[0].1,
            vec![
                Argument::Read(1),
                Argument::Write(2),
                Argument::Read(3),
                Argument::Write(4),
                Argument::Integer(128),
                Argument::Float(f64::from(1e-6_f32)),
            ]
        );
    }
}
