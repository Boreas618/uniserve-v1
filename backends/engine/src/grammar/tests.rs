//! Tests for byte-level CFG compilation (`json_object`, `json_schema`, `regex`, `choice`,
//! `tool_choice` across all `ToolCallFormat`s, reasoning prefixes) and `VocabIndex` bitmasking.

use serde_json::json;

use super::*;

fn weather_tools() -> Vec<ToolDef> {
    vec![
        ToolDef {
            name: "get_weather".to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    "days": {"type": "integer", "minimum": 1}
                },
                "required": ["city"],
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "ping".to_owned(),
            parameters: json!({"type": "object", "properties": {}, "additionalProperties": false}),
        },
    ]
}

#[test]
fn json_object_accepts_valid_objects_and_rejects_non_objects() {
    let g = compile_json_object().unwrap();
    assert!(GrammarMatcher::accepts_str(&g, "{}"));
    assert!(GrammarMatcher::accepts_str(
        &g,
        r#"{"a": 1, "b": [true, false, null, "hi\n\"\\u0041"], "c": {"nested": -3.14e+2}}"#
    ));
    assert!(!GrammarMatcher::accepts_str(&g, "[1, 2, 3]"));
    assert!(!GrammarMatcher::accepts_str(&g, r#""hello""#));
    assert!(!GrammarMatcher::accepts_str(&g, r#"{"a": 1,}"#));
    assert!(!GrammarMatcher::accepts_str(&g, r#"{"unclosed": 1"#));
}

#[test]
fn json_schema_enforces_required_types_enums_arrays_patterns_and_recursive_refs() {
    let schema = json!({
        "type": "object",
        "properties": {
            "id": {"type": "integer", "minimum": 0},
            "status": {"enum": ["ok", "error"]},
            "date": {"type": "string", "format": "date"},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
            "note": {"type": ["string", "null"]}
        },
        "required": ["id", "status", "tags"],
        "additionalProperties": false
    });
    let g = compile_json_schema(&schema).unwrap();

    assert!(GrammarMatcher::accepts_str(
        &g,
        r#"{"id": 42, "status": "ok", "tags": ["a"]}"#
    ));
    assert!(GrammarMatcher::accepts_str(
        &g,
        r#"{"id": 0, "status": "error", "date": "2026-12-16", "tags": ["x", "y"], "note": null}"#
    ));
    // Missing required field, negative integer when minimum=0, invalid enum, >maxItems, extra key.
    assert!(!GrammarMatcher::accepts_str(
        &g,
        r#"{"id": 1, "status": "ok"}"#
    ));
    assert!(!GrammarMatcher::accepts_str(
        &g,
        r#"{"id": -1, "status": "ok", "tags": ["a"]}"#
    ));
    assert!(!GrammarMatcher::accepts_str(
        &g,
        r#"{"id": 1, "status": "maybe", "tags": ["a"]}"#
    ));
    assert!(!GrammarMatcher::accepts_str(
        &g,
        r#"{"id": 1, "status": "ok", "tags": ["a", "b", "c"]}"#
    ));
    assert!(!GrammarMatcher::accepts_str(
        &g,
        r#"{"id": 1, "status": "ok", "tags": ["a"], "extra": 1}"#
    ));

    // Recursive linked list via `$defs` / `$ref`.
    let recursive = json!({
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "val": {"type": "integer"},
                    "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
                },
                "required": ["val", "next"],
                "additionalProperties": false
            }
        },
        "$ref": "#/$defs/Node"
    });
    let rg = compile_json_schema(&recursive).unwrap();
    assert!(GrammarMatcher::accepts_str(
        &rg,
        r#"{"val": 1, "next": {"val": 2, "next": null}}"#
    ));
    assert!(!GrammarMatcher::accepts_str(&rg, r#"{"val": 1}"#));
}

#[test]
fn regex_and_choice_compile_and_validate() {
    let choice = compile_choice(&["yes".to_owned(), "no".to_owned(), "maybe".to_owned()]).unwrap();
    assert!(GrammarMatcher::accepts_str(&choice, "yes"));
    assert!(GrammarMatcher::accepts_str(&choice, "maybe"));
    assert!(!GrammarMatcher::accepts_str(&choice, "ye"));
    assert!(!GrammarMatcher::accepts_str(&choice, "yes!"));
    assert!(compile_choice(&[]).is_err());

    let rx = compile_regex(r"^[A-Z]{2}-[0-9]{2,4}(?:-[a-z]+)?$").unwrap();
    assert!(GrammarMatcher::accepts_str(&rx, "AB-12"));
    assert!(GrammarMatcher::accepts_str(&rx, "XY-1234-ok"));
    assert!(!GrammarMatcher::accepts_str(&rx, "ab-12"));
    assert!(!GrammarMatcher::accepts_str(&rx, "AB-1"));
    assert!(compile_regex("(unclosed").is_err());
}

#[test]
fn tool_choice_compiles_for_dsml_json_xml_control_and_parallel_false() {
    let tools = weather_tools();

    // DSML single named call with enum string parameter.
    let dsml = compile_tool_call(
        ToolCallFormat::Dsml,
        &tools,
        &ToolChoiceConstraint::Named {
            name: "get_weather".to_owned(),
            parallel: false,
        },
    )
    .unwrap();
    let valid_dsml = "<｜DSML｜ calls>\n\
<｜DSML｜ invoke name=\"get_weather\">\n\
<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n\
<｜DSML｜ parameter name=\"unit\" string=\"true\">celsius</｜DSML｜ parameter>\n\
<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
</｜DSML｜ calls>";
    assert!(GrammarMatcher::accepts_str(&dsml, valid_dsml));
    // Disallowed enum value and parallel second call must be rejected.
    assert!(!GrammarMatcher::accepts_str(
        &dsml,
        &valid_dsml.replace("celsius", "kelvin")
    ));
    let parallel_dsml = "<｜DSML｜ calls>\n\
<｜DSML｜ invoke name=\"get_weather\">\n\
<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
<｜DSML｜ invoke name=\"get_weather\">\n\
<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
</｜DSML｜ calls>";
    assert!(!GrammarMatcher::accepts_str(&dsml, parallel_dsml));

    // DSML parallel=true accepts multiple calls.
    let dsml_par = compile_tool_call(
        ToolCallFormat::Dsml,
        &tools,
        &ToolChoiceConstraint::Required { parallel: true },
    )
    .unwrap();
    assert!(GrammarMatcher::accepts_str(&dsml_par, parallel_dsml));

    // JSON format.
    let json_g = compile_tool_call(
        ToolCallFormat::Json,
        &tools,
        &ToolChoiceConstraint::Required { parallel: false },
    )
    .unwrap();
    assert!(GrammarMatcher::accepts_str(
        &json_g,
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"NYC\", \"days\": 2}}\n</tool_call>"
    ));
    assert!(!GrammarMatcher::accepts_str(&json_g, "plain text response"));

    // XML format.
    let xml_g = compile_tool_call(
        ToolCallFormat::Xml,
        &tools,
        &ToolChoiceConstraint::Named {
            name: "get_weather".to_owned(),
            parallel: false,
        },
    )
    .unwrap();
    assert!(GrammarMatcher::accepts_str(
        &xml_g,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
    ));

    // Unknown tool name is rejected cleanly.
    assert!(
        compile_tool_call(
            ToolCallFormat::Dsml,
            &tools,
            &ToolChoiceConstraint::Named {
                name: "nonexistent".to_owned(),
                parallel: false,
            },
        )
        .is_err()
    );
}

#[test]
fn reasoning_prefix_allows_thinking_before_constrained_output() {
    let base = compile_json_schema(&json!({
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
        "additionalProperties": false
    }))
    .unwrap();

    // Prompt opened `<think>`: completion must close `</think>` then emit exact JSON.
    let in_think = base
        .clone()
        .with_reasoning_prefix("<think>", "</think>", true)
        .unwrap();
    assert!(GrammarMatcher::accepts_str(
        &in_think,
        "Let me think about </thi... 2+2=4.\n</think>\n\n{\"answer\": 4}"
    ));
    assert!(!GrammarMatcher::accepts_str(&in_think, "{\"answer\": 4}"));
    assert!(!GrammarMatcher::accepts_str(
        &in_think,
        "thought</think>\nnot json"
    ));

    // Prompt did not open `<think>`: accepts either direct JSON or `<think>...</think>` + JSON.
    let opt_think = base
        .with_reasoning_prefix("<think>", "</think>", false)
        .unwrap();
    assert!(GrammarMatcher::accepts_str(&opt_think, "{\"answer\": 4}"));
    assert!(GrammarMatcher::accepts_str(
        &opt_think,
        "<think>plan</think>\n{\"answer\": 4}"
    ));
}

#[test]
fn vocab_index_masks_valid_tokens_and_gates_eos_on_acceptance() {
    // Small multi-byte token vocabulary + EOS token id 0.
    let tokens: Vec<Vec<u8>> = vec![
        b"<eos>".to_vec(),      // 0: EOS
        b"{\"ok\":".to_vec(),   // 1
        b" true}".to_vec(),     // 2
        b" false}".to_vec(),    // 3
        b" \"bad\"}".to_vec(),  // 4
        b"plain text".to_vec(), // 5
    ];
    let vocab = VocabIndex::new(tokens, vec![0]);
    let schema = json!({
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": false
    });
    let g = compile_json_schema(&schema).unwrap();
    let mut matcher = GrammarMatcher::new(g);

    let is_allowed = |mask: &[u32], id: u32| (mask[(id / 32) as usize] & (1u32 << (id % 32))) != 0;

    // Step 0: only `{"ok":` (1) can begin the object; EOS (0) and others are banned.
    let m0 = matcher.allowed_mask(&vocab);
    assert!(!is_allowed(&m0, 0));
    assert!(is_allowed(&m0, 1));
    assert!(!is_allowed(&m0, 2));
    assert!(!is_allowed(&m0, 4));
    assert!(!is_allowed(&m0, 5));
    let b0 = matcher.ban_mask(&vocab);
    assert!(!is_allowed(&b0, 1)); // unbanned
    assert!(is_allowed(&b0, 0)); // banned

    // Advance `{"ok":` -> only ` true}` (2) and ` false}` (3) are allowed; string `"bad"}` banned.
    assert!(matcher.advance_token(&vocab, 1));
    let m1 = matcher.allowed_mask(&vocab);
    assert!(!is_allowed(&m1, 0));
    assert!(is_allowed(&m1, 2));
    assert!(is_allowed(&m1, 3));
    assert!(!is_allowed(&m1, 4));

    // Advance ` true}` -> grammar is accepting, so EOS (0) is now allowed!
    assert!(matcher.advance_token(&vocab, 2));
    assert!(matcher.is_accepting());
    let m2 = matcher.allowed_mask(&vocab);
    assert!(is_allowed(&m2, 0));
    assert!(!is_allowed(&m2, 1));
}
