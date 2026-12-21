//! Zero-Dependency WebAssembly Linear-Memory Edge ABI (`v0.0.7`).
//!
//! Exposes `ToolLattice` directly to browsers, Cloudflare Workers, Node.js, Bun,
//! Deno, and Wasmtime with ZERO `wasm-bindgen` and ZERO npm dependencies.
//!
//! Calling convention:
//! - Host allocates input UTF-8 bytes via `tl_wasm_alloc(len)`, writes into linear
//!   memory, invokes any `tl_wasm_*` entrypoint, and frees input via `tl_wasm_dealloc`.
//! - Functions returning UTF-8 JSON pack `(ptr << 32) | len` into a `u64` (`BigInt` in JS).
//!   The host reads `memory.buffer[ptr..ptr+len]` and frees it with `tl_wasm_dealloc(ptr, len)`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::audit::{AuditEventKind, AuditLog};
use crate::dual_stream_router::DualStreamRouter;
use crate::embedders::SemanticConceptEmbedder;
use crate::error::LatticeError;
use crate::harness::ToolLattice;
use crate::index::SubwordHashEmbedder;
use crate::json_parse::parse_json;
use crate::registry::ToolFilter;
use crate::security::scope_meet;
use crate::skills::SkillCatalog;
use crate::types::{
    ContextBudget, JsonValue, ParamSpec, ParamType, ToolAnnotations, ToolDescriptor, ToolSource,
    WorldState,
};

const WASM_VERSION: &str = "0.0.8";

struct WasmEngine {
    lattice: ToolLattice,
    skills: SkillCatalog,
    audit: AuditLog,
    world: WorldState,
}

#[derive(Default)]
struct EngineTable {
    next_id: u32,
    map: BTreeMap<u32, WasmEngine>,
}

thread_local! {
    static ENGINES: RefCell<EngineTable> = RefCell::new(EngineTable::default());
}

/// Allocates `len` bytes in WASM linear memory for host-to-guest UTF-8 transfers.
#[no_mangle]
pub extern "C" fn tl_wasm_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let buf = vec![0u8; len].into_boxed_slice();
    Box::into_raw(buf).cast::<u8>()
}

/// Frees a buffer previously allocated by `tl_wasm_alloc` or returned packed in a `u64`.
///
/// # Safety
/// `ptr` and `len` must exactly match a buffer allocated by `tl_wasm_alloc` or returned by
/// a `tl_wasm_*` function, and must not be freed more than once.
#[no_mangle]
pub unsafe extern "C" fn tl_wasm_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let slice = std::ptr::slice_from_raw_parts_mut(ptr, len);
    let _ = Box::from_raw(slice);
}

fn read_utf8(ptr: *const u8, len: usize) -> Result<String, String> {
    if len == 0 {
        return Ok(String::new());
    }
    if ptr.is_null() {
        return Err("null input pointer".into());
    }
    // Safety: host passes valid linear-memory slice `(ptr, len)`.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(bytes)
        .map(ToString::to_string)
        .map_err(|e| format!("invalid UTF-8 input: {e}"))
}

fn pack_utf8(s: String) -> u64 {
    let bytes = s.into_bytes().into_boxed_slice();
    let len = bytes.len();
    let ptr = Box::into_raw(bytes).cast::<u8>() as usize;
    ((ptr as u64) << 32) | (len as u64)
}

fn json_err(msg: &str) -> u64 {
    let mut m = BTreeMap::new();
    m.insert("ok".into(), JsonValue::Bool(false));
    m.insert("error".into(), JsonValue::Str(msg.to_string()));
    pack_utf8(JsonValue::Object(m).to_canonical_json())
}

/// Returns packed UTF-8 `"0.0.7"`.
#[no_mangle]
pub extern "C" fn tl_wasm_version() -> u64 {
    pack_utf8(WASM_VERSION.to_string())
}

/// Creates a new `ToolLattice` WASM engine.
/// Input JSON (optional): `{"workspace":"/workspace","embedder":"semantic_concept"|"subword"}`.
/// Returns handle ID `>= 1` (`0` on error).
#[no_mangle]
pub extern "C" fn tl_wasm_engine_new(cfg_ptr: *const u8, cfg_len: usize) -> u32 {
    let cfg_str = read_utf8(cfg_ptr, cfg_len).unwrap_or_default();
    let (workspace, use_subword) = if let Ok(v) = parse_json(&cfg_str) {
        let ws = v
            .as_object()
            .and_then(|o| o.get("workspace"))
            .and_then(JsonValue::as_str)
            .unwrap_or("/workspace")
            .to_string();
        let sub = v
            .as_object()
            .and_then(|o| o.get("embedder"))
            .and_then(JsonValue::as_str)
            .map(|s| s == "subword")
            .unwrap_or(false);
        (ws, sub)
    } else {
        ("/workspace".to_string(), false)
    };

    let lattice = if use_subword {
        ToolLattice::new(&workspace).with_embedder(Box::new(SubwordHashEmbedder))
    } else {
        ToolLattice::new(&workspace).with_embedder(Box::new(SemanticConceptEmbedder))
    };

    ENGINES.with(|cell| {
        let mut table = cell.borrow_mut();
        table.next_id = table.next_id.saturating_add(1);
        let id = table.next_id;
        table.map.insert(
            id,
            WasmEngine {
                lattice,
                skills: SkillCatalog::new(),
                audit: AuditLog::new(),
                world: WorldState::new(),
            },
        );
        id
    })
}

/// Destroys a previously created WASM engine handle.
#[no_mangle]
pub extern "C" fn tl_wasm_engine_free(handle: u32) {
    ENGINES.with(|cell| {
        cell.borrow_mut().map.remove(&handle);
    });
}

/// Loads a `Lattice-Decide-10M v4/v5` (`TLD2`) binary directly from WASM linear memory.
///
/// # Safety
/// `ptr` and `len` must reference a valid `TLD2` byte slice allocated in WASM linear memory.
#[no_mangle]
pub unsafe extern "C" fn tl_wasm_load_neural_v4(handle: u32, ptr: *const u8, len: usize) -> u64 {
    if ptr.is_null() || len == 0 {
        return json_err("null or empty TLD2 buffer");
    }
    let bytes = std::slice::from_raw_parts(ptr, len);
    let router = match DualStreamRouter::from_tld_bytes(bytes) {
        Ok(r) => Arc::new(r),
        Err(e) => return json_err(&e.to_string()),
    };
    let vocab_size = router.config().vocab_size;
    let arch = if router.config().is_v7 {
        "dual_stream_v7"
    } else {
        "dual_stream_v4"
    };
    ENGINES.with(|cell| {
        let mut table = cell.borrow_mut();
        let Some(eng) = table.map.get_mut(&handle) else {
            return json_err("invalid WASM engine handle");
        };
        eng.lattice.dual_stream_router = Some(router);
        eng.lattice.rebuild_v4_embeds();
        let mut m = BTreeMap::new();
        m.insert("ok".into(), JsonValue::Bool(true));
        m.insert("arch".into(), JsonValue::Str(arch.into()));
        m.insert("vocab_size".into(), JsonValue::Int(vocab_size as i64));
        pack_utf8(JsonValue::Object(m).to_canonical_json())
    })
}

/// Runs the 3-tier hybrid `ToolLattice + Lattice-Decide-10M v4/v5` decision cascade inside WASM.
/// Input JSON: `{"query":"...","budget":"slm_4k"|"slm_8k"|"llm_128k","world_predicates":[...]}`.
#[no_mangle]
pub extern "C" fn tl_wasm_plan_turn_v4(handle: u32, ptr: *const u8, len: usize) -> u64 {
    let raw = match read_utf8(ptr, len) {
        Ok(s) => s,
        Err(e) => return json_err(&e),
    };
    let parsed = match parse_json(&raw) {
        Ok(v) => v,
        Err(e) => return json_err(&e.to_string()),
    };
    let Some(obj) = parsed.as_object() else {
        return json_err("expected JSON object");
    };
    let Some(query) = obj.get("query").and_then(JsonValue::as_str) else {
        return json_err("missing 'query'");
    };
    let budget = match obj.get("budget").and_then(JsonValue::as_str).unwrap_or("slm_4k") {
        "slm_8k" | "8k" => ContextBudget::slm_8k(),
        "llm_128k" | "128k" => ContextBudget::llm_128k(),
        _ => ContextBudget::slm_4k(),
    };
    ENGINES.with(|cell| {
        let mut table = cell.borrow_mut();
        let Some(eng) = table.map.get_mut(&handle) else {
            return json_err("invalid WASM engine handle");
        };
        let mut world = eng.world.clone();
        if let Some(JsonValue::Array(preds)) = obj.get("world_predicates") {
            for p in preds.iter().filter_map(JsonValue::as_str) {
                world.predicates.insert(p.to_string());
            }
        }
        match eng.lattice.plan_turn_hybrid_v4(query, &world, budget) {
            Ok(dec) => {
                let mut m = BTreeMap::new();
                m.insert("ok".into(), JsonValue::Bool(true));
                m.insert(
                    "selected".into(),
                    JsonValue::Array(dec.selected_tool_ids.into_iter().map(JsonValue::Str).collect()),
                );
                m.insert("abstained".into(), JsonValue::Bool(dec.abstained));
                m.insert(
                    "abstain_prob".into(),
                    JsonValue::Float(f64::from(dec.decision.abstain_prob)),
                );
                m.insert("guard_flagged".into(), JsonValue::Bool(dec.guard_flagged));
                m.insert(
                    "guard_prob".into(),
                    JsonValue::Float(f64::from(dec.decision.guard_prob)),
                );
                m.insert(
                    "mode".into(),
                    JsonValue::Str(format!("{:?}", dec.decision.recommended_mode)),
                );
                pack_utf8(JsonValue::Object(m).to_canonical_json())
            }
            Err(e) => json_err(&e.to_string()),
        }
    })
}

/// Registers a tool JSON descriptor through `MCP-Guard` + `ETDI` SHA-256 pinning.
#[no_mangle]
pub extern "C" fn tl_wasm_register_tool(handle: u32, ptr: *const u8, len: usize) -> u64 {
    let raw = match read_utf8(ptr, len) {
        Ok(s) => s,
        Err(e) => return json_err(&e),
    };
    let tool = match parse_wasm_tool_json(&raw) {
        Ok(t) => t,
        Err(e) => return json_err(&e),
    };
    let id = tool.id.clone();

    ENGINES.with(|cell| {
        let mut table = cell.borrow_mut();
        let Some(eng) = table.map.get_mut(&handle) else {
            return json_err("invalid WASM engine handle");
        };
        match eng.lattice.register_tool(tool) {
            Ok(hash) => {
                eng.audit.record(AuditEventKind::ToolRegistered {
                    tool_id: id.clone(),
                    content_hash: hash.clone(),
                    source: "wasm".into(),
                });
                let mut m = BTreeMap::new();
                m.insert("ok".into(), JsonValue::Bool(true));
                m.insert("tool_id".into(), JsonValue::Str(id));
                m.insert("content_hash".into(), JsonValue::Str(hash));
                pack_utf8(JsonValue::Object(m).to_canonical_json())
            }
            Err(LatticeError::PoisoningDetected { id, findings }) => {
                eng.audit.record(AuditEventKind::ToolQuarantined {
                    tool_id: id.clone(),
                    findings: findings.clone(),
                });
                let mut m = BTreeMap::new();
                m.insert("ok".into(), JsonValue::Bool(false));
                m.insert("quarantined".into(), JsonValue::Bool(true));
                m.insert("tool_id".into(), JsonValue::Str(id));
                m.insert(
                    "findings".into(),
                    JsonValue::Array(findings.into_iter().map(JsonValue::Str).collect()),
                );
                pack_utf8(JsonValue::Object(m).to_canonical_json())
            }
            Err(e) => json_err(&e.to_string()),
        }
    })
}

/// Ingests raw `SKILL.md` markdown through `MCP-Guard` + `ETDI` SHA-256 pinning and syncs L0 into the planner.
#[no_mangle]
pub extern "C" fn tl_wasm_register_skill_md(handle: u32, ptr: *const u8, len: usize) -> u64 {
    let raw_md = match read_utf8(ptr, len) {
        Ok(s) => s,
        Err(e) => return json_err(&e),
    };

    ENGINES.with(|cell| {
        let mut table = cell.borrow_mut();
        let Some(eng) = table.map.get_mut(&handle) else {
            return json_err("invalid WASM engine handle");
        };
        let known = eng.lattice.known_namespaces().clone();
        match eng.skills.register_markdown(&raw_md, None, &known) {
            Ok(hash) => {
                let sync = eng.skills.sync_into_lattice(&mut eng.lattice);
                let mut m = BTreeMap::new();
                m.insert("ok".into(), JsonValue::Bool(true));
                m.insert("content_hash".into(), JsonValue::Str(hash));
                m.insert(
                    "approved_skills".into(),
                    JsonValue::Int(eng.skills.approved_count() as i64),
                );
                m.insert(
                    "synced".into(),
                    JsonValue::Array(sync.approved.into_iter().map(JsonValue::Str).collect()),
                );
                pack_utf8(JsonValue::Object(m).to_canonical_json())
            }
            Err(e) => {
                eng.audit.record(AuditEventKind::SkillQuarantined {
                    slug: "skill".into(),
                    reason: e.to_string(),
                });
                json_err(&e.to_string())
            }
        }
    })
}

/// Hydrates (`L2`) an approved `SKILL.md` playbook (full or targeted `## Section`) and asserts
/// `skill:<slug>:loaded` into `WorldState`.
/// Input JSON: `{"skill":"prod_db_migration","section":"Pre-Flight Checklist"}`.
#[no_mangle]
pub extern "C" fn tl_wasm_hydrate_skill(handle: u32, ptr: *const u8, len: usize) -> u64 {
    let raw = match read_utf8(ptr, len) {
        Ok(s) => s,
        Err(e) => return json_err(&e),
    };
    let parsed = match parse_json(&raw) {
        Ok(v) => v,
        Err(e) => return json_err(&e.to_string()),
    };
    let Some(obj) = parsed.as_object() else {
        return json_err("expected JSON object");
    };
    let Some(skill) = obj
        .get("skill")
        .or_else(|| obj.get("slug"))
        .and_then(JsonValue::as_str)
    else {
        return json_err("missing 'skill' field");
    };
    let section = obj.get("section").and_then(JsonValue::as_str);

    ENGINES.with(|cell| {
        let mut table = cell.borrow_mut();
        let Some(eng) = table.map.get_mut(&handle) else {
            return json_err("invalid WASM engine handle");
        };
        match eng.skills.hydrate(skill, section) {
            Ok(hyd) => {
                eng.world.predicates.insert(hyd.loaded_predicate.clone());
                eng.audit.record(AuditEventKind::SkillHydrated {
                    slug: hyd.slug.clone(),
                    section: hyd.section.clone(),
                    hydrated_tokens: hyd.hydrated_tokens,
                    full_tokens: hyd.full_tokens,
                });
                let mut m = BTreeMap::new();
                m.insert("ok".into(), JsonValue::Bool(true));
                m.insert("skill".into(), hyd.to_json_value());
                pack_utf8(JsonValue::Object(m).to_canonical_json())
            }
            Err(e) => json_err(&e.to_string()),
        }
    })
}

/// Plans a turn using Goldilocks + Horn-Clause Logic + Ready-Frontier + optional `MiniScope` role scopes.
/// Input JSON: `{"query":"...","budget":"slm_4k"|"slm_8k"|"llm_128k","world_predicates":[...],"role_scopes":[...],"read_only":false}`.
#[no_mangle]
pub extern "C" fn tl_wasm_plan_turn(handle: u32, ptr: *const u8, len: usize) -> u64 {
    let raw = match read_utf8(ptr, len) {
        Ok(s) => s,
        Err(e) => return json_err(&e),
    };
    let parsed = match parse_json(&raw) {
        Ok(v) => v,
        Err(e) => return json_err(&e.to_string()),
    };
    let Some(obj) = parsed.as_object() else {
        return json_err("expected JSON object");
    };
    let Some(query) = obj.get("query").and_then(JsonValue::as_str) else {
        return json_err("missing 'query'");
    };
    let budget = match obj.get("budget").and_then(JsonValue::as_str).unwrap_or("slm_8k") {
        "slm_4k" | "4k" => ContextBudget::slm_4k(),
        "llm_128k" | "128k" => ContextBudget::llm_128k(),
        _ => ContextBudget::slm_8k(),
    };

    ENGINES.with(|cell| {
        let mut table = cell.borrow_mut();
        let Some(eng) = table.map.get_mut(&handle) else {
            return json_err("invalid WASM engine handle");
        };

        let mut world = eng.world.clone();
        if let Some(JsonValue::Array(preds)) = obj.get("world_predicates") {
            for p in preds.iter().filter_map(JsonValue::as_str) {
                world.predicates.insert(p.to_string());
            }
        }
        if obj.get("read_only").and_then(JsonValue::as_bool).unwrap_or(false) {
            world.read_only_mode = true;
        }
        let mut filter = ToolFilter::approved_only();
        if world.read_only_mode {
            filter.read_only_only = true;
        }
        if let Some(JsonValue::Array(scopes)) = obj.get("role_scopes") {
            let req: BTreeSet<String> = scopes
                .iter()
                .filter_map(JsonValue::as_str)
                .map(ToString::to_string)
                .collect();
            world.granted_scopes = scope_meet(eng.lattice.policy.granted_scopes(), &req);
        }

        match eng.lattice.plan_turn(query, &world, budget, Some(&filter)) {
            Ok(plan) => {
                let kv_hit = eng
                    .lattice
                    .session
                    .as_ref()
                    .map(|s| s.commitment.prefix_hash == plan.projected_prompt.prefix_hash)
                    .unwrap_or(true);
                eng.audit.record(AuditEventKind::TurnPlanned {
                    turn_id: plan.turn_id,
                    ready_count: plan.ready_frontier.ready_tool_ids.len(),
                    locked_count: plan.ready_frontier.locked_goal_ids.len(),
                    compact_tokens: plan.working_set.metrics.total_compact_tokens,
                    verbose_tokens: plan.working_set.metrics.total_verbose_tokens,
                    kv_cache_hit: kv_hit,
                });

                let mut m = BTreeMap::new();
                m.insert("ok".into(), JsonValue::Bool(true));
                m.insert("turn_id".into(), JsonValue::Int(plan.turn_id as i64));
                m.insert(
                    "ready_tools".into(),
                    JsonValue::Array(
                        plan.ready_frontier
                            .ready_tool_ids
                            .into_iter()
                            .map(JsonValue::Str)
                            .collect(),
                    ),
                );
                m.insert(
                    "locked_goals".into(),
                    JsonValue::Array(
                        plan.ready_frontier
                            .locked_goal_ids
                            .into_iter()
                            .map(JsonValue::Str)
                            .collect(),
                    ),
                );
                m.insert(
                    "compact_tokens".into(),
                    JsonValue::Int(plan.working_set.metrics.total_compact_tokens as i64),
                );
                m.insert(
                    "rendered_frontier_compact".into(),
                    JsonValue::Str(plan.rendered_frontier_compact),
                );
                m.insert("kv_cache_hit".into(), JsonValue::Bool(kv_hit));
                pack_utf8(JsonValue::Object(m).to_canonical_json())
            }
            Err(e) => json_err(&e.to_string()),
        }
    })
}

/// Records online metric-learning selection feedback inside WASM.
/// Input JSON: `{"query":"...","tool_id":"...","success":true,"hard_negatives":[...]}`.
#[no_mangle]
pub extern "C" fn tl_wasm_record_feedback(handle: u32, ptr: *const u8, len: usize) -> u64 {
    let raw = match read_utf8(ptr, len) {
        Ok(s) => s,
        Err(e) => return json_err(&e),
    };
    let parsed = match parse_json(&raw) {
        Ok(v) => v,
        Err(e) => return json_err(&e.to_string()),
    };
    let Some(obj) = parsed.as_object() else {
        return json_err("expected JSON object");
    };
    let (Some(query), Some(tool_id)) = (
        obj.get("query").and_then(JsonValue::as_str),
        obj.get("tool_id").and_then(JsonValue::as_str),
    ) else {
        return json_err("missing 'query' or 'tool_id'");
    };
    let success = obj
        .get("success")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let negs_owned: Vec<String> = match obj.get("hard_negatives") {
        Some(JsonValue::Array(arr)) => arr
            .iter()
            .filter_map(JsonValue::as_str)
            .map(ToString::to_string)
            .collect(),
        _ => Vec::new(),
    };

    ENGINES.with(|cell| {
        let mut table = cell.borrow_mut();
        let Some(eng) = table.map.get_mut(&handle) else {
            return json_err("invalid WASM engine handle");
        };
        let negs: Vec<&str> = negs_owned.iter().map(String::as_str).collect();
        eng.lattice
            .record_selection_feedback(query, tool_id, success, &negs);
        pack_utf8(r#"{"ok":true}"#.to_string())
    })
}

/// Exports unified learned state (`OnlineToolAligner` + `ToolTransitionGraph`) as canonical JSON.
#[no_mangle]
pub extern "C" fn tl_wasm_export_state(handle: u32) -> u64 {
    ENGINES.with(|cell| {
        let table = cell.borrow();
        let Some(eng) = table.map.get(&handle) else {
            return json_err("invalid WASM engine handle");
        };
        pack_utf8(eng.lattice.export_learned_state_json())
    })
}

/// Restores unified learned state JSON into a WASM engine handle.
#[no_mangle]
pub extern "C" fn tl_wasm_import_state(handle: u32, ptr: *const u8, len: usize) -> u64 {
    let raw = match read_utf8(ptr, len) {
        Ok(s) => s,
        Err(e) => return json_err(&e),
    };
    ENGINES.with(|cell| {
        let mut table = cell.borrow_mut();
        let Some(eng) = table.map.get_mut(&handle) else {
            return json_err("invalid WASM engine handle");
        };
        match eng.lattice.import_learned_state_json(&raw) {
            Ok(()) => pack_utf8(r#"{"ok":true}"#.to_string()),
            Err(e) => json_err(&e.to_string()),
        }
    })
}

/// Exports the verified SHA-256 hash-chained audit summary + JSONL stream from WASM.
#[no_mangle]
pub extern "C" fn tl_wasm_audit_summary(handle: u32) -> u64 {
    ENGINES.with(|cell| {
        let table = cell.borrow();
        let Some(eng) = table.map.get(&handle) else {
            return json_err("invalid WASM engine handle");
        };
        pack_utf8(eng.audit.summary_json().to_canonical_json())
    })
}

fn parse_wasm_tool_json(raw: &str) -> Result<ToolDescriptor, String> {
    let parsed = parse_json(raw).map_err(|e| e.to_string())?;
    let obj = parsed
        .as_object()
        .ok_or_else(|| "tool JSON must be an object".to_string())?;
    let name_full = obj
        .get("name")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing tool 'name'".to_string())?;
    let (ns, local) = match name_full.split_once('.') {
        Some((n, l)) if !n.is_empty() && !l.is_empty() => (n, l),
        _ => ("wasm", name_full),
    };
    let description = obj
        .get("description")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();

    let mut params = Vec::new();
    if let Some(schema) = obj.get("inputSchema").and_then(JsonValue::as_object) {
        let req_set: BTreeSet<&str> = match schema.get("required") {
            Some(JsonValue::Array(arr)) => arr.iter().filter_map(JsonValue::as_str).collect(),
            _ => BTreeSet::new(),
        };
        if let Some(props) = schema.get("properties").and_then(JsonValue::as_object) {
            for (pname, pval) in props {
                let pdesc = pval
                    .as_object()
                    .and_then(|o| o.get("description"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let ptype = match pval
                    .as_object()
                    .and_then(|o| o.get("type"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("string")
                {
                    "integer" => ParamType::Int {
                        min: None,
                        max: None,
                    },
                    "number" => ParamType::Float,
                    "boolean" => ParamType::Bool,
                    _ => ParamType::Str,
                };
                if req_set.contains(pname.as_str()) {
                    params.push(ParamSpec::required(pname, ptype, pdesc));
                } else {
                    params.push(ParamSpec::optional(pname, ptype, None, pdesc));
                }
            }
        }
    }

    let read_only = obj
        .get("read_only")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let mut ann = if read_only {
        ToolAnnotations::read_only_local()
    } else {
        ToolAnnotations::mutating_local()
    };
    if let Some(JsonValue::Array(scopes)) = obj.get("required_scopes") {
        ann.required_scopes = scopes
            .iter()
            .filter_map(JsonValue::as_str)
            .map(ToString::to_string)
            .collect();
    } else {
        ann.required_scopes.clear();
    }

    let mut tool = ToolDescriptor::new(
        ns,
        local,
        "1.0.0",
        &description,
        params,
        "Json",
        ann,
        ToolSource::Native,
    );
    if let Some(JsonValue::Array(pres)) = obj.get("preconditions") {
        tool.preconditions = pres
            .iter()
            .filter_map(JsonValue::as_str)
            .map(ToString::to_string)
            .collect();
    }
    if let Some(JsonValue::Array(effs)) = obj.get("add_effects") {
        tool.add_effects = effs
            .iter()
            .filter_map(JsonValue::as_str)
            .map(ToString::to_string)
            .collect();
    }
    if let Some(JsonValue::Array(sqs)) = obj.get("synthetic_queries") {
        tool.synthetic_queries = sqs
            .iter()
            .filter_map(JsonValue::as_str)
            .map(ToString::to_string)
            .collect();
    }
    tool.recompute_hash();
    Ok(tool)
}
