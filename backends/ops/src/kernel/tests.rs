mod kernel_tests {
    use super::super::{Arguments, CubinMetadata, DevicePtr, Image, NativeLibrary, Replacement};
    use crate::{Error, Operand};
    use tensor::DType;

    /// A metadata record of `_kernel` taking `signature` (a JSON object, in parameter order) and
    /// `global_scratch_size` bytes of global scratch, the other fields as Triton writes them for a
    /// plain kernel.
    fn metadata(signature: &str, global_scratch_size: u64) -> CubinMetadata {
        let signature: serde_json::Value =
            serde_json::from_str(signature).expect("the signature is a JSON object");
        let record = serde_json::json!({
            "name": "_kernel",
            "num_warps": 4,
            "shared": 0,
            "num_ctas": 1,
            "launch_pdl": false,
            "launch_cooperative_grid": false,
            "signature": signature,
            "global_scratch_size": global_scratch_size,
            "global_scratch_align": 1,
            "profile_scratch_size": 0,
            "profile_scratch_align": 1,
            "definitions": {"BLOCK": 1024, "PDL": false},
        });
        CubinMetadata::parse(record.to_string().as_bytes()).expect("the metadata parses")
    }

    /// A module compiled from another source of the same call takes the call's launch when it
    /// states the launch interface the call reads (its parameters, scratch, definitions, cluster
    /// and launch modes), with its own block and dynamic shared memory; other definitions make the
    /// call's launch another, which a capture states; other parameters fit no launch of the call.
    #[test]
    fn a_module_of_the_same_launch_interface_takes_the_launch() {
        let kept = metadata(r#"{"x_ptr": "*bf16", "n": "i32"}"#, 0);
        let mut other_block = kept.clone();
        other_block.num_warps = 8;
        other_block.shared = 4096;
        assert_eq!(
            kept.replacement(&other_block).unwrap(),
            Replacement::Function
        );

        let mut other_definitions = kept.clone();
        other_definitions
            .definitions
            .insert("BLOCK".to_owned(), serde_json::json!(2048));
        assert_eq!(
            kept.replacement(&other_definitions).unwrap(),
            Replacement::Capture
        );
        let mut other_cluster = kept.clone();
        other_cluster.num_ctas = 2;
        assert_eq!(
            kept.replacement(&other_cluster).unwrap(),
            Replacement::Capture
        );

        let other_parameters = metadata(r#"{"x_ptr": "*bf16", "n": "i32", "m": "i32"}"#, 0);
        assert!(matches!(
            kept.replacement(&other_parameters),
            Err(Error::Signature { .. })
        ));
    }

    /// The words the driver reads at each of `parameters`' addresses.
    fn read(parameters: &[*mut std::ffi::c_void]) -> Vec<u64> {
        parameters
            .iter()
            // SAFETY: every entry points at a word the arguments own and keep while borrowed.
            .map(|&parameter| unsafe { *(parameter as *const u64) })
            .collect()
    }

    /// The refusal of `arguments` launching `module`: the operator, the kernel and the problem.
    fn refusal(
        arguments: &mut Arguments,
        module: &CubinMetadata,
    ) -> (&'static str, String, String) {
        match arguments.parameters(module) {
            Err(Error::Signature {
                operator,
                kernel,
                problem,
            }) => (operator, kernel, problem),
            Err(other) => panic!("a disagreement is a signature refusal, not {other}"),
            Ok(_) => panic!("the words disagree with the signature and were accepted"),
        }
    }

    #[test]
    fn a_launch_passes_each_named_word_in_its_parameters_type_then_the_two_scratch_addresses() {
        let module = metadata(
            r#"{"x":"*bf16","rows":"i32","offset":"i64","eps":"fp32","wide":"fp64","bits":"u8"}"#,
            0,
        );
        let mut arguments = Arguments::new("operator");
        arguments
            .pointer(
                "x",
                &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
            )
            .u32("rows", 7)
            .i32("offset", -3)
            .f32("eps", 0.5)
            .f64("wide", 0.25)
            .flag("bits", true);

        // The program's six parameters, then the global and the profile scratch address Triton's
        // launcher appends and its PTX declares whatever their size is. The driver reads each
        // parameter's bytes from the low bytes of its word: `-3` is the `i64` two's complement.
        let words = read(arguments.parameters(&module).unwrap());
        assert_eq!(
            words,
            [
                0x1000,
                7,
                (-3_i64) as u64,
                u64::from(0.5_f32.to_bits()),
                0.25_f64.to_bits(),
                1,
                0,
                0
            ]
        );
    }

    /// A pointer parameter indexes its operand in the elements its type states: a view of
    /// another element size is refused before the launch, whatever access it was lent with,
    /// while a view of the same size (an `I32` view of `U32` bits) and a byte pointer, which a
    /// C entry's opaque buffer is, take it.
    #[test]
    fn a_pointer_parameter_refuses_an_operand_of_another_element_size() {
        let module = metadata(r#"{"cache_ptr":"*bf16","n":"i32"}"#, 0);
        let lent = Operand::meta(DevicePtr::from_address(0x2000), tensor::DType::I32, &[4]);

        let mut arguments = Arguments::new("operator");
        arguments.view("cache_ptr", &lent).u32("n", 4);
        match arguments.parameters(&module).unwrap_err() {
            Error::Signature { problem, .. } => {
                assert!(problem.contains("`cache_ptr`"), "{problem}");
            }
            other => panic!("expected a signature refusal, not {other}"),
        }

        let halves = Operand::meta(DevicePtr::from_address(0x2000), tensor::DType::F16, &[4]);
        let mut arguments = Arguments::new("operator");
        arguments.view("cache_ptr", &halves).u32("n", 4);
        assert_eq!(
            read(arguments.parameters(&module).unwrap()),
            [0x2000, 4, 0, 0]
        );

        let bytes = metadata(r#"{"buffer":"*u8","n":"i32"}"#, 0);
        let mut arguments = Arguments::new("operator");
        arguments.view("buffer", &lent).u32("n", 16);
        assert_eq!(
            read(arguments.parameters(&bytes).unwrap()),
            [0x2000, 16, 0, 0]
        );
    }

    #[test]
    fn a_signature_that_names_its_scratch_is_not_counted_twice() {
        // Triton 3.7's metadata may record the two scratch addresses inside the signature, and the
        // launch appends those two slots itself. A module of two parameters therefore takes two
        // packed words, not four.
        let module = metadata(
            r#"{"x":"*bf16","rows":"i32","global_scratch":"*i8","profile_scratch":"*i8"}"#,
            0,
        );
        let mut arguments = Arguments::new("operator");
        arguments
            .pointer(
                "x",
                &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
            )
            .u32("rows", 7);
        assert_eq!(arguments.parameters(&module).unwrap().len(), 4);
    }

    #[test]
    fn a_list_of_another_length_is_refused_with_both_lists() {
        let module = metadata(r#"{"x":"*bf16","rows":"i32","eps":"fp32"}"#, 0);
        let mut short = Arguments::new("rms_norm");
        short
            .pointer(
                "x",
                &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
            )
            .u32("rows", 7);

        let (operator, kernel, problem) = refusal(&mut short, &module);
        assert_eq!((operator, kernel.as_str()), ("rms_norm", "_kernel"));
        assert!(problem.contains("packs 2 words (`x`, `rows`)"), "{problem}");
        assert!(problem.contains("takes 3 parameters"), "{problem}");
        assert!(problem.contains("`eps`: fp32"), "{problem}");
    }

    #[test]
    fn a_word_named_for_another_parameter_is_refused_by_position_and_both_names() {
        // Two words of one type packed in each other's place: the count and every kind agree, and
        // only the names tell the program would read the row count as the column count.
        let module = metadata(r#"{"x":"*bf16","rows":"i32","columns":"i32"}"#, 0);
        let mut swapped = Arguments::new("operator");
        swapped
            .pointer(
                "x",
                &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
            )
            .u32("columns", 64)
            .u32("rows", 7);

        let (operator, kernel, problem) = refusal(&mut swapped, &module);
        assert_eq!((operator, kernel.as_str()), ("operator", "_kernel"));
        assert!(
            problem.contains("packs `columns` at position 1, where the kernel takes `rows`"),
            "{problem}"
        );
    }

    #[test]
    fn a_scalar_where_the_program_reads_an_address_is_refused_and_so_is_the_reverse() {
        let module = metadata(r#"{"x":"*bf16","rows":"i32"}"#, 0);

        let mut scalar = Arguments::new("operator");
        scalar.u64("x", 0x1000).u32("rows", 7);
        let (_, _, problem) = refusal(&mut scalar, &module);
        assert!(
            problem.contains("the integer 4096 for `x` at position 0"),
            "{problem}"
        );
        assert!(problem.contains("`*bf16`"), "{problem}");

        let mut address = Arguments::new("operator");
        address
            .pointer(
                "x",
                &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
            )
            .pointer(
                "rows",
                &Operand::meta(DevicePtr::from_address(0x2000), DType::U8, &[1]),
            );
        let (_, _, problem) = refusal(&mut address, &module);
        assert!(
            problem.contains("the device address 0x2000 for `rows` at position 1"),
            "{problem}"
        );
    }

    #[test]
    fn an_integer_the_parameters_type_does_not_hold_is_refused() {
        // A `u32` fills an `i32` parameter while the `i32` holds it; beyond `i32::MAX` the program
        // would read a negative number.
        let module = metadata(r#"{"rows":"i32","bits":"u16"}"#, 0);

        let mut wide = Arguments::new("operator");
        wide.u32("rows", 3_000_000_000).u32("bits", 1);
        let (_, _, problem) = refusal(&mut wide, &module);
        assert!(
            problem.contains("the integer 3000000000 for `rows` at position 0"),
            "{problem}"
        );
        assert!(
            problem.contains("`i32` parameter does not hold"),
            "{problem}"
        );

        let mut negative = Arguments::new("operator");
        negative.i32("rows", 1).i64("bits", -1);
        let (_, _, problem) = refusal(&mut negative, &module);
        assert!(problem.contains("the integer -1 for `bits`"), "{problem}");
        assert!(problem.contains("`u16`"), "{problem}");
    }

    #[test]
    fn a_float_and_an_integer_never_fill_each_others_parameters() {
        let module = metadata(r#"{"eps":"fp32","rows":"i32"}"#, 0);

        let mut integer = Arguments::new("operator");
        integer.u32("eps", 1).u32("rows", 7);
        let (_, _, problem) = refusal(&mut integer, &module);
        assert!(problem.contains("`eps` at position 0"), "{problem}");

        let mut float = Arguments::new("operator");
        float.f32("eps", 1e-6).f32("rows", 7.0);
        let (_, _, problem) = refusal(&mut float, &module);
        assert!(problem.contains("the f32 7 for `rows`"), "{problem}");

        // A float of either width fills a floating parameter as the parameter's type: the
        // `f64` reaches the `fp32` parameter as the FP32 number nearest it.
        let mut double = Arguments::new("operator");
        double.f64("eps", 1e-6).u32("rows", 7);
        let words = read(double.parameters(&module).unwrap());
        assert_eq!(words[..2], [u64::from(1e-6_f32.to_bits()), 7]);
    }

    #[test]
    fn a_parameter_of_a_type_no_word_fills_is_refused_by_name() {
        let module = metadata(r#"{"descriptor":"nvTmaDesc"}"#, 0);
        let mut arguments = Arguments::new("operator");
        arguments.u64("descriptor", 0);
        let (_, _, problem) = refusal(&mut arguments, &module);
        assert!(
            problem.contains("parameter 0 `descriptor` is `nvTmaDesc`"),
            "{problem}"
        );
    }

    #[test]
    fn global_scratch_is_a_value_the_caller_supplies_and_its_absence_is_refused() {
        let module = metadata(r#"{"x":"*bf16"}"#, 4096);
        let mut arguments = Arguments::new("operator");
        arguments.pointer(
            "x",
            &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
        );
        arguments.scratch(Some(&Operand::meta(
            DevicePtr::from_address(0x2000),
            DType::U8,
            &[1],
        )));
        // One declared parameter and the two scratch addresses, the global one supplied.
        assert_eq!(
            read(arguments.parameters(&module).unwrap()),
            [0x1000, 0x2000, 0]
        );

        let mut without = Arguments::new("operator");
        without.pointer(
            "x",
            &Operand::meta(DevicePtr::from_address(0x1000), DType::U8, &[1]),
        );
        let (_, _, problem) = refusal(&mut without, &module);
        assert!(problem.contains("global scratch"), "{problem}");
    }

    /// A load entry that refuses the module's directory refuses the module, with the entry's
    /// status: a module installed without its directory would fail at its first launch instead.
    /// `getpid` stands in for an entry that returns a nonzero status.
    #[test]
    fn a_load_entry_s_refusal_refuses_the_module() {
        let library = NativeLibrary::open("libc.so.6").expect("the C library loads");
        let kernel = Image::load_native(library, "getpid").expect("the entry resolves");
        let refused = kernel
            .load_directory("getpid", std::path::Path::new("/module"))
            .unwrap_err();
        assert!(
            matches!(&refused, Error::Native { entry, status, .. } if entry == "getpid" && *status != 0),
            "{refused}"
        );
        let missing = kernel
            .load_directory(
                "evoserve_no_such_load_entry",
                std::path::Path::new("/module"),
            )
            .unwrap_err();
        assert!(
            missing.to_string().contains("evoserve_no_such_load_entry"),
            "{missing}"
        );
    }
}

mod native_positional_tests {
    use std::process::Command;

    use crate::compute::Arg;

    use super::super::*;

    /// Compiles a minimal C native library with `metadata.json`, loads it via
    /// [`Image::load_native_with_metadata`], and verifies unified positional packing (matching
    /// cubin launches) for both successful execution and error-buffer propagation.
    #[test]
    fn native_so_launches_via_unified_positional_arguments() {
        let dir = std::env::temp_dir().join(format!(
            "evoserve_native_positional_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");

        let c_src = r#"
#include <stdint.h>
#include <string.h>

typedef struct {
    void* out;
    uint32_t count;
    int32_t fail;
    float scale;
    char error[128];
} TestCall;

int32_t evoserve_launch(TestCall* call, void* stream) {
    (void)stream;
    if (call->fail != 0) {
        strncpy(call->error, "intentional native failure", sizeof(call->error) - 1);
        call->error[sizeof(call->error) - 1] = '\0';
        return 7;
    }
    float* data = (float*)call->out;
    for (uint32_t i = 0; i < call->count; ++i) {
        data[i] = (float)(i + 1) * call->scale;
    }
    return 0;
}
"#;
        let c_path = dir.join("test_mod.c");
        let so_path = dir.join("module.so");
        std::fs::write(&c_path, c_src).expect("write C source");

        let compiled = Command::new("cc")
            .args(["-shared", "-fPIC", "-O2"])
            .arg(&c_path)
            .arg("-o")
            .arg(&so_path)
            .output()
            .expect("cc runs");
        assert!(
            compiled.status.success(),
            "cc failed: {}",
            String::from_utf8_lossy(&compiled.stderr)
        );

        let metadata: NativeMetadata = serde_json::from_str(
            r#"{
                "name": "evoserve_launch",
                "signature": {
                    "out": "*fp32",
                    "count": "u32",
                    "fail": "i32",
                    "scale": "fp32"
                },
                "error_bytes": 128
            }"#,
        )
        .expect("parse metadata");

        let library = platform::NativeLibrary::open(&so_path).expect("open native so");
        let image = Image::load_native_with_metadata(library, "evoserve_launch", Some(metadata))
            .expect("load native so");
        let mut output = [0.0f32; 4];
        // The host array the native entry writes, as a view of no lease: no capture reads it.
        let written = crate::Operand::meta(
            DevicePtr::from_address(output.as_mut_ptr() as u64),
            tensor::DType::F32,
            &[4],
        );

        // 1. Success path: positional arguments packed into C-aligned struct fields.
        let args = [
            Arg::Pointer(&written),
            Arg::U32(4),
            Arg::I32(0),
            Arg::F32(2.5),
        ];
        image
            .native_positional(&args, None)
            .expect("positional native launch succeeds");
        assert_eq!(output, [2.5, 5.0, 7.5, 10.0]);

        // 2. Error path: non-zero return reads trailing C error buffer.
        let fail_args = [
            Arg::Pointer(&written),
            Arg::U32(4),
            Arg::I32(1),
            Arg::F32(2.5),
        ];
        let err = image
            .native_positional(&fail_args, None)
            .expect_err("nonzero status fails");
        let msg = err.to_string();
        assert!(
            msg.contains("intentional native failure"),
            "unexpected error: {msg}"
        );

        // 3. Missing metadata must return an explicit Metadata error rather than blindly casting
        // raw 8-byte words into a C struct (UB).
        let library_no_meta = platform::NativeLibrary::open(&so_path).expect("reopen native so");
        let image_no_meta = Image::load_native(library_no_meta, "evoserve_launch")
            .expect("load native without meta");
        let no_meta_err = image_no_meta
            .native_positional(&args, None)
            .expect_err("missing metadata must be refused");
        assert!(
            matches!(no_meta_err, Error::Metadata(_)),
            "expected Error::Metadata, got {no_meta_err:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Verifies inline `"char[512]"` error buffers (such as `evoserve_moe_sort_call`), fixed
    /// signed fields (`"i64=-1"`), and lossless `f32 -> f64` widening (`evoserve_dense_attention_call`).
    #[test]
    fn native_metadata_packs_inline_error_fixed_fields_and_f32_to_f64() {
        let moe_sort_meta: NativeMetadata = serde_json::from_str(
            r#"{
                "name": "evoserve_launch",
                "signature": {
                    "ids": "*i32",
                    "scales": "*u8",
                    "tile_to_expert": "*i32",
                    "tile_to_limit": "*i32",
                    "expanded_to_permuted": "*i32",
                    "permuted_to_expanded": "*i32",
                    "total_padded_tokens": "*i32",
                    "num_non_exiting_tiles": "*i32",
                    "tokens": "i64",
                    "top": "i64",
                    "experts": "i64",
                    "local_experts": "i64",
                    "local_offset": "i64",
                    "tile_tokens": "i64",
                    "scales_dtype": "i64",
                    "error": "char[512]",
                    "live_tokens": "*i32",
                    "permuted_to_token": "*i32"
                },
                "error_bytes": 0
            }"#,
        )
        .expect("parse moe_sort metadata");

        // Views of no lease at the addresses the packed fields state, by address: no capture
        // reads them.
        let views: Vec<crate::Operand> = (1..=9_u64)
            .map(|index| {
                crate::Operand::meta(
                    DevicePtr::from_address(index * 0x1000),
                    tensor::DType::U8,
                    &[1],
                )
            })
            .collect();
        let ptr = |address: u64| Arg::Pointer(&views[(address / 0x1000 - 1) as usize]);
        let (buf, span) = moe_sort_meta
            .pack_positional(&[
                ptr(0x1000),
                ptr(0x2000),
                ptr(0x3000),
                ptr(0x4000),
                ptr(0x5000),
                ptr(0x6000),
                ptr(0x7000),
                ptr(0x8000),
                Arg::U64(16),
                Arg::U64(8),
                Arg::U64(128),
                Arg::U64(128),
                Arg::U64(0),
                Arg::U64(128),
                Arg::U64(5),
                Arg::U64(0), // null live_tokens
                ptr(0x9000),
            ])
            .expect("pack moe_sort");
        assert_eq!(buf.len(), 648);
        assert_eq!(span, Some((120, 512)));
        assert_eq!(u64::from_le_bytes(buf[632..640].try_into().unwrap()), 0);
        assert_eq!(
            u64::from_le_bytes(buf[640..648].try_into().unwrap()),
            0x9000
        );

        let dense_meta: NativeMetadata = serde_json::from_str(
            r#"{
                "name": "evoserve_launch",
                "signature": {
                    "out": "*u8",
                    "scale": "fp64",
                    "window_left": "i64=-1",
                    "causal": "i64"
                },
                "error_bytes": 512
            }"#,
        )
        .expect("parse dense metadata");
        let (buf, span) = dense_meta
            .pack_positional(&[ptr(0x1000), Arg::F32(0.125), Arg::U64(0)])
            .expect("pack dense");
        assert_eq!(buf.len(), 32 + 512);
        assert_eq!(span, Some((32, 512)));
        assert_eq!(
            f64::from_le_bytes(buf[8..16].try_into().unwrap()),
            0.125_f64
        );
        assert_eq!(i64::from_le_bytes(buf[16..24].try_into().unwrap()), -1_i64);
        assert_eq!(i64::from_le_bytes(buf[24..32].try_into().unwrap()), 0_i64);
    }

    #[test]
    fn cubin_arguments_accept_zero_as_null_pointer_and_refuse_nonzero_scalar() {
        let meta = CubinMetadata::parse(
            serde_json::json!({
                "name": "_nullable",
                "num_warps": 4,
                "shared": 0,
                "num_ctas": 1,
                "launch_pdl": false,
                "launch_cooperative_grid": false,
                "signature": { "opt": "*i32" },
                "global_scratch_size": 0,
                "global_scratch_align": 1,
                "profile_scratch_size": 0,
                "profile_scratch_align": 1,
                "definitions": {}
            })
            .to_string()
            .as_bytes(),
        )
        .expect("metadata");
        let mut null_args = Arguments::new("test");
        null_args.u64("opt", 0);
        assert!(null_args.parameters(&meta).is_ok());

        let mut bad_args = Arguments::new("test");
        bad_args.u64("opt", 0x1000);
        assert!(bad_args.parameters(&meta).is_err());
    }
}
