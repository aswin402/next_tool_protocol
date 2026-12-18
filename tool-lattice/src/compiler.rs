//! Iteration 5a: Deterministic Compact Schema Compiler (TSCG-inspired) &
//! Argument Canonicalizer (`ToolSandbox` + Anthropic *poka-yoke*).
//!
//! Compiles verbose JSON Schemas into an ultra-compact, unambiguous signature
//! grammar that cuts schema tokens by ~55%-70% while embedding concrete
//! `input_examples`, negative routing boundaries (`[NOT: ...]`), and logical
//! preconditions (`[PRE: ...]`) — leveling the playing field between 3B SLMs
//! and frontier LLMs.

use std::collections::BTreeMap;

use crate::error::{LatticeError, Result};
use crate::json_parse::{extract_first_json_object, parse_json_prefix_lenient};
use crate::types::{estimate_tokens, JsonValue, ParamSpec, ParamType, ToolDescriptor};

#[derive(Debug, Clone, Copy)]
pub struct CompileOptions {
    pub include_example: bool,
    pub include_anti_patterns: bool,
    pub include_preconditions: bool,
    pub max_desc_chars: usize,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            include_example: true,
            include_anti_patterns: true,
            include_preconditions: true,
            max_desc_chars: 96,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompiledTool {
    pub tool_id: String,
    pub compact_wire: String,
    pub compact_tokens: usize,
    pub verbose_json_tokens: usize,
    pub compression_ratio: f64,
}

/// Compiles a single `ToolDescriptor` into deterministic TSCG compact wire format.
pub fn compile_tool(tool: &ToolDescriptor, opts: CompileOptions) -> CompiledTool {
    let params_sig: Vec<String> = tool.params.iter().map(ParamSpec::compact_sig).collect();
    let mut out = format!(
        "{}({})->{}",
        tool.id,
        params_sig.join(","),
        tool.return_type
    );

    // Compact summary comment (single line, bounded length).
    let desc = truncate_inline(&tool.description, opts.max_desc_chars);
    out.push_str(" # ");
    out.push_str(&desc);

    if opts.include_preconditions && !tool.preconditions.is_empty() {
        out.push_str(" [PRE:");
        out.push_str(&tool.preconditions.join(","));
        out.push(']');
    }

    if opts.include_anti_patterns && !tool.anti_patterns.is_empty() {
        let anti = truncate_inline(&tool.anti_patterns.join("; "), 64);
        out.push_str(" [NOT:");
        out.push_str(&anti);
        out.push(']');
    }

    if opts.include_example {
        if let Some(ex) = tool.input_examples.first() {
            out.push_str(" ex:");
            out.push_str(&JsonValue::Object(ex.clone()).to_canonical_json());
        }
    }

    let compact_tokens = estimate_tokens(&out);
    let verbose_json_tokens = tool.verbose_json_tokens();
    let compression_ratio = if verbose_json_tokens > 0 {
        1.0 - (compact_tokens as f64 / verbose_json_tokens as f64)
    } else {
        0.0
    };

    CompiledTool {
        tool_id: tool.id.clone(),
        compact_wire: out,
        compact_tokens,
        verbose_json_tokens,
        compression_ratio,
    }
}

/// Compiles a full working set plus optional topological prerequisite hints into
/// one prompt-ready block.
pub fn render_working_set_block(
    tools: &[&ToolDescriptor],
    execution_chains: &[Vec<String>],
    opts: CompileOptions,
) -> (String, usize, usize) {
    let mut lines = Vec::with_capacity(tools.len() + execution_chains.len() + 2);
    let mut compact_tok = 0usize;
    let mut verbose_tok = 0usize;

    lines.push("TOOLS (compact grammar; call by exact id):".to_string());
    for tool in tools {
        let compiled = compile_tool(tool, opts);
        compact_tok += compiled.compact_tokens;
        verbose_tok += compiled.verbose_json_tokens;
        lines.push(compiled.compact_wire);
    }

    if !execution_chains.is_empty() {
        lines.push("PREREQUISITE ORDER:".to_string());
        for chain in execution_chains {
            let hint = format!("  {}", chain.join(" -> "));
            compact_tok += estimate_tokens(&hint);
            lines.push(hint);
        }
    }

    (lines.join("\n"), compact_tok, verbose_tok)
}

/// Compiles ONLY the executable Ready Frontier `F*(S*, W)` in compact TSCG wire
/// format, paired with an opaque progress cue when downstream goals remain locked.
///
/// Crucially, locked tool identifiers are NEVER echoed into the prompt ("Pink Elephant"
/// prevention): naming a locked tool causes small models' attention to copy the locked
/// identifier into premature calls instead of invoking the ready prerequisite.
pub fn render_frontier_block(
    ready_tools: &[&ToolDescriptor],
    locked_goal_ids: &[String],
    completed_prereq_ids: &[String],
    opts: CompileOptions,
) -> (String, usize, usize) {
    let mut lines = Vec::with_capacity(ready_tools.len() + 4);
    let mut compact_tok = 0usize;
    let mut verbose_tok = 0usize;

    lines.push("READY TOOLS (you have live access to these; call exact id now):".to_string());
    for tool in ready_tools {
        let compiled = compile_tool(tool, opts);
        compact_tok += compiled.compact_tokens;
        verbose_tok += compiled.verbose_json_tokens;
        lines.push(compiled.compact_wire);
    }

    if !completed_prereq_ids.is_empty() {
        let done_line = format!("COMPLETED STEPS: {}", completed_prereq_ids.join(", "));
        compact_tok += estimate_tokens(&done_line);
        lines.push(done_line);
    }

    if !locked_goal_ids.is_empty() {
        let locked_line = format!(
            "WORKFLOW PROGRESS: {} downstream step(s) will unlock automatically after you invoke a READY TOOL above now.",
            locked_goal_ids.len()
        );
        compact_tok += estimate_tokens(&locked_line);
        lines.push(locked_line);
    }

    (lines.join("\n"), compact_tok, verbose_tok)
}

/// Tool call parsed from raw SLM/LLM text output across JSON, Pythonic, or hybrid
/// function-call syntaxes.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedToolCall {
    pub tool_id: String,
    pub args: BTreeMap<String, JsonValue>,
}

/// Universal Polyglot Tool-Call Parser.
///
/// Deterministically extracts tool calls from model text output across:
/// 1. Standard JSON envelopes (`{"tool":"...","args":{...}}`, `{"name":"...","arguments":{...}}`,
///    `{"calls":[...]}`) including flat-arg JSON and lenient regex escapes (`\s`, `\.`).
/// 2. Pythonic call syntax (`<|tool_call_start|>[tool.id(k="v", n=120)]<|tool_call_end|>`
///    or bare `tool.id(k="v")`) used natively by LFM2.5, Gorilla/BFCL, and code-tuned SLMs.
/// 3. Hybrid function-JSON calls (`tool.id({"k":"v"})`).
pub fn parse_model_tool_calls(content: &str) -> Vec<ParsedToolCall> {
    let mut calls = Vec::new();

    // 1. Try JSON envelope first (supports strict + lenient regex escapes + markdown fences).
    if let Some(JsonValue::Object(obj)) = extract_first_json_object(content) {
        if let Some(JsonValue::Array(arr)) = obj.get("calls") {
            for item in arr {
                if let Some(m) = item.as_object() {
                    if let Some(tc) = parse_json_call_object(m) {
                        calls.push(tc);
                    }
                }
            }
        } else if let Some(tc) = parse_json_call_object(&obj) {
            calls.push(tc);
        }
    }
    if !calls.is_empty() {
        return calls;
    }

    // 2. Fallback: cursor-based Pythonic & hybrid `tool.id(k=v)` / `tool.id({...})` scanner.
    parse_function_style_calls(content)
}

fn parse_json_call_object(obj: &BTreeMap<String, JsonValue>) -> Option<ParsedToolCall> {
    let name_key = if obj.contains_key("tool") {
        "tool"
    } else if obj.contains_key("name") {
        "name"
    } else if obj.contains_key("tool_id") {
        "tool_id"
    } else {
        return None;
    };
    let name = obj.get(name_key).and_then(JsonValue::as_str)?.trim();
    if name.is_empty() {
        return None;
    }

    let args = if let Some(m) = obj
        .get("args")
        .or_else(|| obj.get("arguments"))
        .and_then(JsonValue::as_object)
    {
        m.clone()
    } else if let Some(JsonValue::Str(s)) = obj.get("args").or_else(|| obj.get("arguments")) {
        extract_first_json_object(s)
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default()
    } else {
        // Flat-argument SLM fallback: `{"tool":"weather.get_forecast","city":"Tokyo"}`
        let mut flat = BTreeMap::new();
        for (k, v) in obj {
            if k != name_key && k != "args" && k != "arguments" {
                flat.insert(k.clone(), v.clone());
            }
        }
        flat
    };

    Some(ParsedToolCall {
        tool_id: name.to_string(),
        args,
    })
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_tool_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-')
}

fn is_param_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')
}

fn skip_ascii_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn parse_function_style_calls(text: &str) -> Vec<ParsedToolCall> {
    let bytes = text.as_bytes();
    let mut calls = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        // Skip string literals outside tool calls so prose quotes don't mislead us.
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(bytes.len());
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        if is_ident_start(bytes[i]) {
            let start = i;
            // Ensure we are at an identifier boundary (not middle of a word).
            let prev_is_ident = start > 0 && is_tool_ident_char(bytes[start - 1]);
            if !prev_is_ident {
                let mut end = start + 1;
                while end < bytes.len() && is_tool_ident_char(bytes[end]) {
                    end += 1;
                }
                let ident = &text[start..end];
                let mut cur = end;
                skip_ascii_ws(bytes, &mut cur);

                if cur < bytes.len() && bytes[cur] == b'(' {
                    cur += 1; // consume '('
                    if let Some((args, next_pos)) = parse_call_arg_list(text, cur) {
                        // Guard against stray English prose like `note()` while allowing
                        // namespaced calls (`ci.verify_pipeline()`) or calls with kwargs.
                        let looks_like_tool =
                            ident.contains('.') || ident.contains('_') || !args.is_empty();
                        if looks_like_tool {
                            calls.push(ParsedToolCall {
                                tool_id: ident.to_string(),
                                args,
                            });
                            i = next_pos;
                            continue;
                        }
                    }
                }
                i = end;
                continue;
            }
        }
        i += 1;
    }

    calls
}

fn parse_call_arg_list(
    text: &str,
    mut pos: usize,
) -> Option<(BTreeMap<String, JsonValue>, usize)> {
    let bytes = text.as_bytes();
    skip_ascii_ws(bytes, &mut pos);
    if pos >= bytes.len() {
        return None;
    }

    // Case A: empty argument list `tool()`
    if bytes[pos] == b')' {
        return Some((BTreeMap::new(), pos + 1));
    }

    // Case B: hybrid JSON object argument `tool({"k":"v"})`
    if bytes[pos] == b'{' {
        let (val, consumed) = parse_json_prefix_lenient(&text[pos..]).ok()?;
        let map = val.as_object()?.clone();
        pos += consumed;
        skip_ascii_ws(bytes, &mut pos);
        if pos < bytes.len() && bytes[pos] == b')' {
            return Some((map, pos + 1));
        }
        return None;
    }

    // Case C: Pythonic keyword arguments `tool(k1="v1", k2=120, k3=True)`
    let mut args = BTreeMap::new();
    loop {
        skip_ascii_ws(bytes, &mut pos);
        if pos >= bytes.len() {
            return None;
        }
        if bytes[pos] == b')' {
            return Some((args, pos + 1));
        }

        // Parse key identifier (or quoted key).
        let key = if bytes[pos] == b'"' || bytes[pos] == b'\'' {
            let (kv, consumed) = parse_json_prefix_lenient(&text[pos..]).ok()?;
            pos += consumed;
            kv.as_str()?.to_string()
        } else if is_ident_start(bytes[pos]) {
            let k_start = pos;
            pos += 1;
            while pos < bytes.len() && is_param_ident_char(bytes[pos]) {
                pos += 1;
            }
            text[k_start..pos].to_string()
        } else {
            return None;
        };

        skip_ascii_ws(bytes, &mut pos);
        if pos >= bytes.len() || (bytes[pos] != b'=' && bytes[pos] != b':') {
            return None;
        }
        pos += 1; // consume '=' or ':'
        skip_ascii_ws(bytes, &mut pos);
        if pos >= bytes.len() {
            return None;
        }

        let (val, consumed) = parse_json_prefix_lenient(&text[pos..]).ok()?;
        pos += consumed;
        args.insert(key, val);

        skip_ascii_ws(bytes, &mut pos);
        if pos >= bytes.len() {
            return None;
        }
        match bytes[pos] {
            b',' => {
                pos += 1;
            }
            b')' => {
                return Some((args, pos + 1));
            }
            _ => return None,
        }
    }
}

/// Resolves an SLM/LLM-emitted tool name against the active working set without
/// ever guessing when ambiguous.
///
/// 1. Exact match (`orders.refund_order`).
/// 2. Case-insensitive exact match (`Orders.Refund_Order`).
/// 3. Unambiguous bare-name suffix match (`refund_order` -> `orders.refund_order`
///    ONLY when exactly one active tool ends with `.refund_order`).
pub fn resolve_tool_id<'a>(emitted: &str, active_tool_ids: &[&'a str]) -> Option<&'a str> {
    let clean = emitted.trim().trim_matches('"').trim_matches('\'');
    if clean.is_empty() {
        return None;
    }
    if let Some(&exact) = active_tool_ids.iter().find(|&&id| id == clean) {
        return Some(exact);
    }
    if let Some(&ci) = active_tool_ids
        .iter()
        .find(|&&id| id.eq_ignore_ascii_case(clean))
    {
        return Some(ci);
    }
    // Unambiguous separator normalization (`postgres_connect` -> `postgres.connect`).
    let normalized_matches: Vec<&'a str> = active_tool_ids
        .iter()
        .copied()
        .filter(|id| id.replace('.', "_").eq_ignore_ascii_case(clean))
        .collect();
    if normalized_matches.len() == 1 {
        return Some(normalized_matches[0]);
    }
    let suffix = format!(".{clean}");
    let suffix_matches: Vec<&'a str> = active_tool_ids
        .iter()
        .copied()
        .filter(|id| {
            id.len() > suffix.len()
                && id[id.len() - suffix.len()..].eq_ignore_ascii_case(&suffix)
        })
        .collect();
    if suffix_matches.len() == 1 {
        return Some(suffix_matches[0]);
    }
    None
}

/// Result of canonicalizing & validating raw LLM/SLM-emitted tool arguments.
#[derive(Debug, Clone)]
pub struct CanonicalizedArgs {
    pub args: BTreeMap<String, JsonValue>,
    pub coercions_applied: Vec<String>,
}

/// Validates and deterministically canonicalizes tool arguments before execution.
///
/// Auto-recovers common SLM/LLM formatting glitches (stringified bools/ints,
/// case-mismatched enums, whitespace padding, relative paths when absolute is
/// required) while strictly rejecting path traversal, out-of-range values, and
/// missing required params with actionable self-correction hints.
pub fn canonicalize_and_validate(
    tool: &ToolDescriptor,
    raw_args: &BTreeMap<String, JsonValue>,
    workspace_root: &str,
) -> Result<CanonicalizedArgs> {
    let mut out = BTreeMap::new();
    let mut coercions = Vec::new();

    for spec in &tool.params {
        match raw_args.get(&spec.name) {
            None => {
                if spec.required {
                    return Err(LatticeError::ValidationFailed {
                        tool_id: tool.id.clone(),
                        parameter: spec.name.clone(),
                        message: "missing required parameter".to_string(),
                        hint: format!(
                            "provide '{}' of type {} ({})",
                            spec.name,
                            spec.param_type.compact_sig(),
                            spec.description
                        ),
                    });
                } else if let Some(def) = &spec.default_repr {
                    if let Some(parsed) = parse_default_literal(def, &spec.param_type) {
                        out.insert(spec.name.clone(), parsed);
                        coercions.push(format!("{}=default({def})", spec.name));
                    }
                }
            }
            Some(val) => {
                // Safe clamping is permitted ONLY for optional parameters on read-only tools
                // (e.g., `limit`, `ttl_sec`). Required params or mutating/financial tools
                // ALWAYS strictly reject out-of-range values.
                let allow_soft_clamp = !spec.required && tool.annotations.read_only;
                let canon = canonicalize_value(
                    &tool.id,
                    &spec.name,
                    val,
                    &spec.param_type,
                    workspace_root,
                    allow_soft_clamp,
                    &mut coercions,
                )?;
                out.insert(spec.name.clone(), canon);
            }
        }
    }

    Ok(CanonicalizedArgs {
        args: out,
        coercions_applied: coercions,
    })
}

fn canonicalize_value(
    tool_id: &str,
    param_name: &str,
    val: &JsonValue,
    expected: &ParamType,
    workspace_root: &str,
    allow_soft_clamp: bool,
    coercions: &mut Vec<String>,
) -> Result<JsonValue> {
    // Recover singleton-array wrapping glitch observed on SLMs (e.g., `[2500]` for scalar `int`).
    if !matches!(expected, ParamType::Array(_) | ParamType::Object(_)) {
        if let JsonValue::Array(items) = val {
            if items.len() == 1 {
                coercions.push(format!("{param_name}:array[1]->scalar"));
                return canonicalize_value(
                    tool_id,
                    param_name,
                    &items[0],
                    expected,
                    workspace_root,
                    allow_soft_clamp,
                    coercions,
                );
            }
        }
    }

    match expected {
        ParamType::Str => match val {
            JsonValue::Str(s) => {
                let trimmed = s.trim();
                if trimmed != s {
                    coercions.push(format!("{param_name}:trimmed"));
                }
                Ok(JsonValue::Str(trimmed.to_string()))
            }
            JsonValue::Int(n) => {
                coercions.push(format!("{param_name}:int->str"));
                Ok(JsonValue::Str(n.to_string()))
            }
            JsonValue::Bool(b) => {
                coercions.push(format!("{param_name}:bool->str"));
                Ok(JsonValue::Str(b.to_string()))
            }
            _ => Err(LatticeError::ValidationFailed {
                tool_id: tool_id.to_string(),
                parameter: param_name.to_string(),
                message: "expected string".to_string(),
                hint: "pass a UTF-8 string value".to_string(),
            }),
        },
        ParamType::Bool => match val {
            JsonValue::Bool(b) => Ok(JsonValue::Bool(*b)),
            JsonValue::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" => {
                    coercions.push(format!("{param_name}:str->bool(true)"));
                    Ok(JsonValue::Bool(true))
                }
                "false" | "0" | "no" => {
                    coercions.push(format!("{param_name}:str->bool(false)"));
                    Ok(JsonValue::Bool(false))
                }
                _ => Err(LatticeError::ValidationFailed {
                    tool_id: tool_id.to_string(),
                    parameter: param_name.to_string(),
                    message: format!("cannot parse '{s}' as boolean"),
                    hint: "use boolean true or false".to_string(),
                }),
            },
            JsonValue::Int(0) => {
                coercions.push(format!("{param_name}:int->bool(false)"));
                Ok(JsonValue::Bool(false))
            }
            JsonValue::Int(1) => {
                coercions.push(format!("{param_name}:int->bool(true)"));
                Ok(JsonValue::Bool(true))
            }
            _ => Err(LatticeError::ValidationFailed {
                tool_id: tool_id.to_string(),
                parameter: param_name.to_string(),
                message: "expected boolean".to_string(),
                hint: "use boolean true or false".to_string(),
            }),
        },
        ParamType::Int { min, max } => {
            let parsed = match val {
                JsonValue::Int(n) => *n,
                JsonValue::Str(s) => {
                    let trimmed = s.trim();
                    let n = trimmed
                        .parse::<i64>()
                        .map_err(|_| LatticeError::ValidationFailed {
                            tool_id: tool_id.to_string(),
                            parameter: param_name.to_string(),
                            message: format!("cannot parse '{trimmed}' as integer"),
                            hint: format!("provide integer matching {}", expected.compact_sig()),
                        })?;
                    coercions.push(format!("{param_name}:str->int"));
                    n
                }
                _ => {
                    return Err(LatticeError::ValidationFailed {
                        tool_id: tool_id.to_string(),
                        parameter: param_name.to_string(),
                        message: "expected integer".to_string(),
                        hint: format!("provide integer matching {}", expected.compact_sig()),
                    })
                }
            };
            let mut final_val = parsed;
            if let Some(lo) = min {
                if final_val < *lo {
                    if allow_soft_clamp {
                        coercions.push(format!("{param_name}:clamped({final_val}->{lo})"));
                        final_val = *lo;
                    } else {
                        return Err(LatticeError::ValidationFailed {
                            tool_id: tool_id.to_string(),
                            parameter: param_name.to_string(),
                            message: format!("value {final_val} below minimum {lo}"),
                            hint: format!("provide integer >= {lo}"),
                        });
                    }
                }
            }
            if let Some(hi) = max {
                if final_val > *hi {
                    if allow_soft_clamp {
                        coercions.push(format!("{param_name}:clamped({final_val}->{hi})"));
                        final_val = *hi;
                    } else {
                        return Err(LatticeError::ValidationFailed {
                            tool_id: tool_id.to_string(),
                            parameter: param_name.to_string(),
                            message: format!("value {final_val} above maximum {hi}"),
                            hint: format!("provide integer <= {hi}"),
                        });
                    }
                }
            }
            Ok(JsonValue::Int(final_val))
        }
        ParamType::Float => match val {
            JsonValue::Float(x) if x.is_finite() => Ok(JsonValue::Float(*x)),
            JsonValue::Int(n) => {
                coercions.push(format!("{param_name}:int->f64"));
                Ok(JsonValue::Float(*n as f64))
            }
            JsonValue::Str(s) => {
                let x = s
                    .trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| LatticeError::ValidationFailed {
                        tool_id: tool_id.to_string(),
                        parameter: param_name.to_string(),
                        message: format!("cannot parse '{s}' as float"),
                        hint: "provide a finite decimal number".to_string(),
                    })?;
                coercions.push(format!("{param_name}:str->f64"));
                Ok(JsonValue::Float(x))
            }
            _ => Err(LatticeError::ValidationFailed {
                tool_id: tool_id.to_string(),
                parameter: param_name.to_string(),
                message: "expected number".to_string(),
                hint: "provide a finite number".to_string(),
            }),
        },
        ParamType::Enum(allowed) => {
            let raw = val.as_str().ok_or_else(|| LatticeError::ValidationFailed {
                tool_id: tool_id.to_string(),
                parameter: param_name.to_string(),
                message: "expected enum string".to_string(),
                hint: format!("allowed values: [{}]", allowed.join(", ")),
            })?;
            let trimmed = raw.trim();
            if allowed.iter().any(|a| a == trimmed) {
                return Ok(JsonValue::Str(trimmed.to_string()));
            }
            if let Some(matched) = allowed
                .iter()
                .find(|a| a.eq_ignore_ascii_case(trimmed))
            {
                coercions.push(format!("{param_name}:case->{matched}"));
                return Ok(JsonValue::Str(matched.clone()));
            }
            Err(LatticeError::ValidationFailed {
                tool_id: tool_id.to_string(),
                parameter: param_name.to_string(),
                message: format!("invalid enum value '{trimmed}'"),
                hint: format!("choose one of: [{}]", allowed.join(", ")),
            })
        }
        ParamType::Path { absolute_only } => {
            let raw = val.as_str().ok_or_else(|| LatticeError::ValidationFailed {
                tool_id: tool_id.to_string(),
                parameter: param_name.to_string(),
                message: "expected path string".to_string(),
                hint: "pass a file path string".to_string(),
            })?;
            let trimmed = raw.trim();
            if trimmed.split('/').any(|seg| seg == "..") {
                return Err(LatticeError::ValidationFailed {
                    tool_id: tool_id.to_string(),
                    parameter: param_name.to_string(),
                    message: "path traversal ('..') is forbidden".to_string(),
                    hint: format!("use a normalized path inside '{workspace_root}'"),
                });
            }
            if *absolute_only && !trimmed.starts_with('/') {
                let root = workspace_root.trim_end_matches('/');
                let clean_rel = trimmed.trim_start_matches("./");
                let resolved = format!("{root}/{clean_rel}");
                coercions.push(format!("{param_name}:rel->abs({resolved})"));
                return Ok(JsonValue::Str(resolved));
            }
            Ok(JsonValue::Str(trimmed.to_string()))
        }
        ParamType::Array(inner) => match val {
            JsonValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for (i, item) in items.iter().enumerate() {
                    let sub_name = format!("{param_name}[{i}]");
                    out.push(canonicalize_value(
                        tool_id,
                        &sub_name,
                        item,
                        inner,
                        workspace_root,
                        false,
                        coercions,
                    )?);
                }
                Ok(JsonValue::Array(out))
            }
            _ => Err(LatticeError::ValidationFailed {
                tool_id: tool_id.to_string(),
                parameter: param_name.to_string(),
                message: "expected array".to_string(),
                hint: format!("provide an array of {}", inner.compact_sig()),
            }),
        },
        ParamType::Object(_) => match val {
            JsonValue::Object(m) => Ok(JsonValue::Object(m.clone())),
            _ => Err(LatticeError::ValidationFailed {
                tool_id: tool_id.to_string(),
                parameter: param_name.to_string(),
                message: "expected object".to_string(),
                hint: "provide a JSON object".to_string(),
            }),
        },
    }
}

fn parse_default_literal(def: &str, ty: &ParamType) -> Option<JsonValue> {
    let trimmed = def.trim().trim_matches('"');
    match ty {
        ParamType::Bool => match trimmed {
            "true" => Some(JsonValue::Bool(true)),
            "false" => Some(JsonValue::Bool(false)),
            _ => None,
        },
        ParamType::Int { .. } => trimmed.parse::<i64>().ok().map(JsonValue::Int),
        ParamType::Float => trimmed.parse::<f64>().ok().map(JsonValue::Float),
        ParamType::Str | ParamType::Enum(_) | ParamType::Path { .. } => {
            Some(JsonValue::Str(trimmed.to_string()))
        }
        _ => None,
    }
}

fn truncate_inline(s: &str, max_chars: usize) -> String {
    let single_line: String = s
        .split_whitespace()
        .collect::<Vec<&str>>()
        .join(" ");
    if single_line.chars().count() <= max_chars {
        single_line
    } else {
        let mut out: String = single_line.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ToolAnnotations, ToolSource};

    #[test]
    fn compact_compiler_achieves_large_token_compression_vs_json_schema() {
        let tool = ToolDescriptor::new(
            "github",
            "create_pr",
            "1.0.0",
            "Open a pull request on GitHub from a pushed feature branch into base branch",
            vec![
                ParamSpec::required("repo", ParamType::Str, "Owner/repo slug e.g. acme/app"),
                ParamSpec::required("title", ParamType::Str, "Pull request title"),
                ParamSpec::required("head", ParamType::Str, "Source feature branch name"),
                ParamSpec::optional("base", ParamType::Str, Some("\"main\""), "Target base branch"),
                ParamSpec::optional("draft", ParamType::Bool, Some("false"), "Create as draft PR"),
                ParamSpec::optional(
                    "format",
                    ParamType::Enum(vec!["concise".to_string(), "detailed".to_string()]),
                    Some("\"concise\""),
                    "Response detail level",
                ),
            ],
            "PrResult",
            ToolAnnotations::external_write(),
            ToolSource::Mcp {
                server: "github".to_string(),
            },
        )
        .with_preconditions(&["auth:github", "git:branch_pushed"])
        .with_anti_patterns(&["list issues or review existing PR"]);

        let compiled = compile_tool(&tool, CompileOptions::default());
        assert!(
            compiled.compression_ratio >= 0.40,
            "expected >=40% compression, got {:.1}% ({} vs {})",
            compiled.compression_ratio * 100.0,
            compiled.compact_tokens,
            compiled.verbose_json_tokens
        );
    }

    #[test]
    fn canonicalizer_fixes_slm_glitches_and_blocks_traversal() {
        let tool = ToolDescriptor::new(
            "fs",
            "read_file",
            "1.0.0",
            "Read workspace file",
            vec![
                ParamSpec::required("path", ParamType::Path { absolute_only: true }, "File path"),
                ParamSpec::optional(
                    "limit",
                    ParamType::Int {
                        min: Some(1),
                        max: Some(2000),
                    },
                    Some("200"),
                    "Max lines",
                ),
                ParamSpec::optional(
                    "mode",
                    ParamType::Enum(vec!["concise".to_string(), "detailed".to_string()]),
                    Some("\"concise\""),
                    "Mode",
                ),
            ],
            "FileContent",
            ToolAnnotations::read_only_local(),
            ToolSource::Native,
        );

        let mut raw = BTreeMap::new();
        raw.insert("path".to_string(), JsonValue::Str("./src/main.rs".to_string()));
        raw.insert("limit".to_string(), JsonValue::Str("500".to_string()));
        raw.insert("mode".to_string(), JsonValue::Str("DETAILED".to_string()));

        let res = canonicalize_and_validate(&tool, &raw, "/workspace/app");
        assert!(res.is_ok());
        if let Ok(canon) = res {
            assert_eq!(
                canon.args["path"],
                JsonValue::Str("/workspace/app/src/main.rs".to_string())
            );
            assert_eq!(canon.args["limit"], JsonValue::Int(500));
            assert_eq!(canon.args["mode"], JsonValue::Str("detailed".to_string()));
            assert_eq!(canon.coercions_applied.len(), 3);
        }

        let mut evil = BTreeMap::new();
        evil.insert("path".to_string(), JsonValue::Str("../../etc/passwd".to_string()));
        assert!(matches!(
            canonicalize_and_validate(&tool, &evil, "/workspace/app"),
            Err(LatticeError::ValidationFailed { .. })
        ));
    }

    #[test]
    fn polyglot_parser_handles_pythonic_hybrid_and_json_slm_outputs() {
        // 1. Liquid LFM2.5 Pythonic syntax with nested SQL parens inside string literal
        let py = r#"<|tool_call_start|>[postgres.query_sql(sql="SELECT count(*) FROM orders")]<|tool_call_end|>"#;
        let parsed = parse_model_tool_calls(py);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].tool_id, "postgres.query_sql");
        assert_eq!(
            parsed[0].args.get("sql").and_then(JsonValue::as_str),
            Some("SELECT count(*) FROM orders")
        );

        // 2. Multi-call Pythonic batch including 0-arg call
        let batch = r#"<|tool_call_start|>[ci.verify_pipeline(), vault.unlock_signing_key(ttl_sec=120)]<|tool_call_end|>"#;
        let parsed_batch = parse_model_tool_calls(batch);
        assert_eq!(parsed_batch.len(), 2);
        assert_eq!(parsed_batch[0].tool_id, "ci.verify_pipeline");
        assert_eq!(parsed_batch[1].tool_id, "vault.unlock_signing_key");
        assert_eq!(
            parsed_batch[1].args.get("ttl_sec").and_then(JsonValue::as_i64),
            Some(120)
        );

        // 3. Hybrid function-JSON syntax
        let hybrid = r#"T3: orders.refund_order({"order_id":"ORD-4821","amount_cents":2500})"#;
        let parsed_hybrid = parse_model_tool_calls(hybrid);
        assert_eq!(parsed_hybrid.len(), 1);
        assert_eq!(parsed_hybrid[0].tool_id, "orders.refund_order");
        assert_eq!(
            parsed_hybrid[0]
                .args
                .get("amount_cents")
                .and_then(JsonValue::as_i64),
            Some(2500)
        );

        // 4. Plain prose apology must NOT trigger a false call
        let prose = "The provided TTL value (3600) exceeds the allowed maximum of 600.";
        assert!(parse_model_tool_calls(prose).is_empty());
    }

    #[test]
    fn bare_name_resolver_resolves_unique_and_rejects_ambiguous() {
        let active = ["orders.get_order", "orders.refund_order"];
        assert_eq!(
            resolve_tool_id("refund_order", &active),
            Some("orders.refund_order")
        );
        assert_eq!(
            resolve_tool_id("orders_get_order", &active),
            Some("orders.get_order")
        );

        let ambiguous = ["github.search_issues", "jira.search_issues"];
        assert_eq!(resolve_tool_id("search_issues", &ambiguous), None);
        assert_eq!(
            resolve_tool_id("github.search_issues", &ambiguous),
            Some("github.search_issues")
        );
    }

    #[test]
    fn canonicalizer_unwraps_singleton_array_and_clamps_only_optional_readonly_bounds() {
        let ro_tool = ToolDescriptor::new(
            "vault",
            "unlock_signing_key",
            "1.0.0",
            "Unlock HSM signing key",
            vec![ParamSpec::optional(
                "ttl_sec",
                ParamType::Int {
                    min: Some(30),
                    max: Some(600),
                },
                Some("120"),
                "TTL",
            )],
            "Receipt",
            ToolAnnotations::external_read(),
            ToolSource::Native,
        );

        let mut ro_args = BTreeMap::new();
        ro_args.insert("ttl_sec".into(), JsonValue::Int(3600));
        let ok = canonicalize_and_validate(&ro_tool, &ro_args, "/workspace");
        assert!(ok.is_ok());
        if let Ok(c) = ok {
            assert_eq!(c.args["ttl_sec"], JsonValue::Int(600));
            assert!(c.coercions_applied.iter().any(|s| s.contains("clamped")));
        }

        let write_tool = ToolDescriptor::new(
            "orders",
            "refund_order",
            "1.0.0",
            "Issue monetary refund",
            vec![ParamSpec::required(
                "amount_cents",
                ParamType::Int {
                    min: Some(1),
                    max: Some(500_000),
                },
                "Refund amount",
            )],
            "Receipt",
            ToolAnnotations::external_write(),
            ToolSource::Native,
        );

        // Singleton-array `[2500]` recovers cleanly when inside bounds
        let mut arr_args = BTreeMap::new();
        arr_args.insert(
            "amount_cents".into(),
            JsonValue::Array(vec![JsonValue::Int(2500)]),
        );
        let unwrapped = canonicalize_and_validate(&write_tool, &arr_args, "/workspace");
        assert!(unwrapped.is_ok());
        if let Ok(c) = unwrapped {
            assert_eq!(c.args["amount_cents"], JsonValue::Int(2500));
        }

        // Out-of-bounds monetary refund MUST still be strictly rejected!
        let mut excess_refund = BTreeMap::new();
        excess_refund.insert("amount_cents".into(), JsonValue::Int(999_999));
        assert!(matches!(
            canonicalize_and_validate(&write_tool, &excess_refund, "/workspace"),
            Err(LatticeError::ValidationFailed { .. })
        ));
    }
}
