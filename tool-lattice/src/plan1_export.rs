//! Plan 1 Baseline Export (`export-plan1`).
//!
//! Exports the 500-tool realistic catalog, all 52 evaluation cases (`orig_18` +
//! `para_10` + `hard_ood_24`), exact Horn-clause prerequisite closures, and live
//! Rust `ToolLattice` (`Subword128` + `Concept256`) baseline selections & latencies
//! into one JSON bundle for head-to-head CPU benchmarking against tiny neural models.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::time::Instant;

use crate::bench::{build_benchmark_scenarios, build_realistic_catalog, ScenarioCategory};
use crate::compiler::{compile_tool, CompileOptions};
use crate::embedders::SemanticConceptEmbedder;
use crate::error::{LatticeError, Result};
use crate::harness::ToolLattice;
use crate::index::{FieldWeights, HybridToolIndex, SubwordHashEmbedder};
use crate::json_parse::parse_json;
use crate::logic::{Feasibility, LogicEngine};
use crate::types::{ContextBudget, JsonValue, WorldState};

struct EvalCase {
    suite: String,
    name: String,
    category: String,
    query: String,
    world_preds: Vec<String>,
    required_tools: Vec<String>,
    prerequisite_tools: Vec<String>,
    forbidden_tools: Vec<String>,
}

fn json_str_list(items: &[String]) -> JsonValue {
    JsonValue::Array(items.iter().cloned().map(JsonValue::Str).collect())
}

fn load_external_cases(path: &str) -> Result<Vec<EvalCase>> {
    let raw = fs::read_to_string(path).map_err(|e| LatticeError::InvalidConfig {
        message: format!("read {path}: {e}"),
    })?;
    let val = parse_json(&raw)?;
    let arr = match &val {
        JsonValue::Array(items) => items,
        _ => {
            return Err(LatticeError::InvalidConfig {
                message: "expected JSON array of cases".into(),
            })
        }
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let get_str = |k: &str| -> String {
            obj.get(k)
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string()
        };
        let get_list = |k: &str| -> Vec<String> {
            match obj.get(k) {
                Some(JsonValue::Array(a)) => a
                    .iter()
                    .filter_map(JsonValue::as_str)
                    .map(String::from)
                    .collect(),
                _ => Vec::new(),
            }
        };
        out.push(EvalCase {
            suite: "hard_ood_24".into(),
            name: get_str("name"),
            category: get_str("category"),
            query: get_str("query"),
            world_preds: get_list("world_preds"),
            required_tools: get_list("required_tools"),
            prerequisite_tools: get_list("prerequisite_tools"),
            forbidden_tools: get_list("forbidden_tools"),
        });
    }
    Ok(out)
}

fn build_para10_cases() -> Vec<EvalCase> {
    type RawCase<'a> = (
        &'a str,
        &'a str,
        &'a [&'a str],
        &'a [&'a str],
        &'a [&'a str],
        &'a [&'a str],
    );
    let raw: &[RawCase<'_>] = &[
        (
            "para_umbrella_paris",
            "Will I need an umbrella in Paris tomorrow?",
            &["weather.get_forecast"],
            &[],
            &["web.search", "shell.exec"],
            &["env:network"],
        ),
        (
            "para_money_back_refund",
            "Give the buyer their money back on ORD-4821 for 2500 cents because the item arrived cracked.",
            &["orders.refund_order"],
            &["orders.get_order"],
            &["mail.send_email"],
            &["env:network"],
        ),
        (
            "para_crashloop_pod",
            "Why did api-7f9b crashloop in prod?",
            &["k8s.pod_logs"],
            &[],
            &["docker.logs", "git.log"],
            &["env:kubeconfig", "env:docker"],
        ),
        (
            "para_chat_room_deploy",
            "Let the team chat room #releases know that v2.4 shipped.",
            &["slack.post_message"],
            &[],
            &["mail.send_email"],
            &["env:network"],
        ),
        (
            "para_electronic_memo",
            "Send an electronic memo to legal@acme.com about Q4 audit readiness.",
            &["mail.send_email"],
            &[],
            &["slack.post_message"],
            &["env:network"],
        ),
        (
            "para_signed_changelog",
            "Put up our signed changelog v2.4.0 saying Bugfixes for customers.",
            &["docs.publish_release_notes"],
            &["ci.verify_pipeline", "vault.unlock_signing_key"],
            &["github.create_pr", "slack.post_message"],
            &["env:network"],
        ),
        (
            "para_compiler_typecheck",
            "Check compiler type warnings in src/parser.rs.",
            &["code.lsp_diagnostics"],
            &[],
            &["shell.exec"],
            &["env:git_repo"],
        ),
        (
            "para_regex_occurrences",
            "Find every regex occurrence of SELECT across local source files.",
            &["code.grep_files"],
            &[],
            &["postgres.query_sql", "web.search"],
            &["env:git_repo", "env:network", "db:postgres_connected"],
        ),
        (
            "para_upload_merge_review",
            "Upload my local git branch and open a GitHub pull request merge review.",
            &["github.create_pr"],
            &["github.authenticate", "git.commit", "git.push"],
            &["github.search_issues"],
            &["env:git_repo", "env:network"],
        ),
        (
            "para_runtime_traceback",
            "Inspect unhandled runtime traceback exceptions in billing service.",
            &["sentry.search_issues"],
            &[],
            &["github.search_issues", "jira.search_issues"],
            &["env:network"],
        ),
    ];

    raw.iter()
        .map(|(name, q, req, pre, forb, wp)| EvalCase {
            suite: "para_10".into(),
            name: (*name).into(),
            category: "paraphrase".into(),
            query: (*q).into(),
            world_preds: wp.iter().map(|s| (*s).into()).collect(),
            required_tools: req.iter().map(|s| (*s).into()).collect(),
            prerequisite_tools: pre.iter().map(|s| (*s).into()).collect(),
            forbidden_tools: forb.iter().map(|s| (*s).into()).collect(),
        })
        .collect()
}

pub fn run_export_plan1(hard_ood_path: &str, out_path: &str) -> Result<()> {
    let catalog = build_realistic_catalog(500);

    let mut sub_lattice = ToolLattice::new("/workspace");
    let mut con_lattice =
        ToolLattice::new("/workspace").with_embedder(Box::new(SemanticConceptEmbedder));
    for t in &catalog {
        let _ = sub_lattice.register_tool(t.clone());
        let _ = con_lattice.register_tool(t.clone());
    }
    sub_lattice.start_session("Plan 1 benchmark.", &[]);
    con_lattice.start_session("Plan 1 benchmark.", &[]);
    sub_lattice.rebuild_index();
    con_lattice.rebuild_index();

    let tool_refs: Vec<&_> = catalog.iter().collect();
    let sub_embedder = SubwordHashEmbedder;
    let bm25_index = HybridToolIndex::build(&tool_refs, &sub_embedder, FieldWeights::default());
    let logic = LogicEngine::new(3);
    let budget = ContextBudget::slm_8k();

    // 1. Export all 500 tools
    let mut tool_objs = Vec::with_capacity(catalog.len());
    for t in &catalog {
        let compiled = compile_tool(t, CompileOptions::default());
        let mut m = BTreeMap::new();
        m.insert("id".into(), JsonValue::Str(t.id.clone()));
        m.insert("namespace".into(), JsonValue::Str(t.namespace.clone()));
        m.insert("name".into(), JsonValue::Str(t.name.clone()));
        m.insert("description".into(), JsonValue::Str(t.description.clone()));
        m.insert("compact_tscg".into(), JsonValue::Str(compiled.compact_wire));
        m.insert(
            "compact_tokens".into(),
            JsonValue::Int(compiled.compact_tokens as i64),
        );
        m.insert(
            "preconditions".into(),
            json_str_list(&t.preconditions),
        );
        m.insert("add_effects".into(), json_str_list(&t.add_effects));
        m.insert(
            "synthetic_queries".into(),
            json_str_list(&t.synthetic_queries),
        );
        m.insert("anti_patterns".into(), json_str_list(&t.anti_patterns));
        tool_objs.push(JsonValue::Object(m));
    }

    // 2. Collect all 52 cases
    let mut cases = Vec::new();
    for sc in build_benchmark_scenarios() {
        let cat = match sc.category {
            ScenarioCategory::SimpleFocused => "simple",
            ScenarioCategory::ComplexMultiDomain => "complex",
            ScenarioCategory::MultiHopPrerequisite => "prereq",
            ScenarioCategory::ConfusableTrap => "trap",
        };
        cases.push(EvalCase {
            suite: "orig_18".into(),
            name: sc.name.into(),
            category: cat.into(),
            query: sc.query.into(),
            world_preds: sc.world.predicates.iter().cloned().collect(),
            required_tools: sc.required_tools.iter().map(|s| (*s).into()).collect(),
            prerequisite_tools: sc.prerequisite_tools.iter().map(|s| (*s).into()).collect(),
            forbidden_tools: sc.forbidden_tools.iter().map(|s| (*s).into()).collect(),
        });
    }
    cases.extend(build_para10_cases());
    cases.extend(load_external_cases(hard_ood_path)?);

    // 3. Evaluate Rust baselines + Logic closures for each case
    let mut case_objs = Vec::with_capacity(cases.len());
    for c in &cases {
        let pred_refs: Vec<&str> = c.world_preds.iter().map(String::as_str).collect();
        let world = WorldState::new().with_predicates(&pred_refs);

        // Warmup once, then measure median of 3 runs for stable microsecond latency
        let _ = sub_lattice.plan_turn(&c.query, &world, budget, None)?;
        let mut sub_lats = [0.0f64; 3];
        let mut sub_plan = None;
        for slot in &mut sub_lats {
            let t0 = Instant::now();
            let p = sub_lattice.plan_turn(&c.query, &world, budget, None)?;
            *slot = t0.elapsed().as_secs_f64() * 1_000_000.0;
            sub_plan = Some(p);
        }
        sub_lats.sort_by(|a, b| a.total_cmp(b));
        let sub_plan = sub_plan.expect("sub_plan computed");

        let _ = con_lattice.plan_turn(&c.query, &world, budget, None)?;
        let mut con_lats = [0.0f64; 3];
        let mut con_plan = None;
        for slot in &mut con_lats {
            let t0 = Instant::now();
            let p = con_lattice.plan_turn(&c.query, &world, budget, None)?;
            *slot = t0.elapsed().as_secs_f64() * 1_000_000.0;
            con_plan = Some(p);
        }
        con_lats.sort_by(|a, b| a.total_cmp(b));
        let con_plan = con_plan.expect("con_plan computed");

        // Top-16 BM25+Subword candidates from Tier-0 index
        let top16 = bm25_index.score_top_candidates(&c.query, &sub_embedder, 16);
        let mut top16_arr = Vec::with_capacity(top16.len());
        for s in &top16 {
            let mut sm = BTreeMap::new();
            sm.insert("id".into(), JsonValue::Str(s.tool_id.clone()));
            sm.insert("score".into(), JsonValue::Float(s.final_score));
            sm.insert("bm25".into(), JsonValue::Float(s.bm25_norm));
            sm.insert("dense".into(), JsonValue::Float(s.semantic_sim));
            top16_arr.push(JsonValue::Object(sm));
        }

        // Compute Horn-clause prerequisite closure for all 500 tools under this case's world
        let eval_all = logic.evaluate_all(&tool_refs, &world);
        let mut prereq_map = BTreeMap::new();
        let mut blocked_ids = Vec::new();
        for (tid, feas) in &eval_all {
            let prereqs = feas.prerequisites();
            if !prereqs.is_empty() {
                prereq_map.insert(tid.clone(), json_str_list(prereqs));
            } else if matches!(feas, Feasibility::Blocked { .. }) {
                blocked_ids.push(tid.clone());
            }
        }

        let sub_sel: Vec<String> = sub_plan
            .working_set
            .tool_ids()
            .into_iter()
            .map(String::from)
            .collect();
        let con_sel: Vec<String> = con_plan
            .working_set
            .tool_ids()
            .into_iter()
            .map(String::from)
            .collect();

        // Also compute raw naive BM25 top-16 IDs for comparison
        let naive_bm25_16: Vec<String> = bm25_index
            .naive_bm25_top_k(&c.query, 16)
            .into_iter()
            .map(|(id, _)| id)
            .collect();

        let mut sub_obj = BTreeMap::new();
        sub_obj.insert("selected".into(), json_str_list(&sub_sel));
        sub_obj.insert("latency_us".into(), JsonValue::Float(sub_lats[1]));
        sub_obj.insert(
            "entropy".into(),
            JsonValue::Float(sub_plan.working_set.metrics.shannon_entropy_nats),
        );
        sub_obj.insert(
            "compact_tokens".into(),
            JsonValue::Int(sub_plan.working_set.metrics.total_compact_tokens as i64),
        );

        let mut con_obj = BTreeMap::new();
        con_obj.insert("selected".into(), json_str_list(&con_sel));
        con_obj.insert("latency_us".into(), JsonValue::Float(con_lats[1]));
        con_obj.insert(
            "entropy".into(),
            JsonValue::Float(con_plan.working_set.metrics.shannon_entropy_nats),
        );
        con_obj.insert(
            "compact_tokens".into(),
            JsonValue::Int(con_plan.working_set.metrics.total_compact_tokens as i64),
        );

        let mut baselines = BTreeMap::new();
        baselines.insert("subword128".into(), JsonValue::Object(sub_obj));
        baselines.insert("concept256".into(), JsonValue::Object(con_obj));
        baselines.insert("tier0_hybrid_top16".into(), JsonValue::Array(top16_arr));
        baselines.insert("naive_bm25_top16".into(), json_str_list(&naive_bm25_16));

        let mut cm = BTreeMap::new();
        cm.insert("suite".into(), JsonValue::Str(c.suite.clone()));
        cm.insert("name".into(), JsonValue::Str(c.name.clone()));
        cm.insert("category".into(), JsonValue::Str(c.category.clone()));
        cm.insert("query".into(), JsonValue::Str(c.query.clone()));
        cm.insert("world_preds".into(), json_str_list(&c.world_preds));
        cm.insert("required_tools".into(), json_str_list(&c.required_tools));
        cm.insert(
            "prerequisite_tools".into(),
            json_str_list(&c.prerequisite_tools),
        );
        cm.insert("forbidden_tools".into(), json_str_list(&c.forbidden_tools));
        cm.insert("prereq_closure".into(), JsonValue::Object(prereq_map));
        cm.insert("blocked_tools".into(), json_str_list(&blocked_ids));
        cm.insert("rust_baselines".into(), JsonValue::Object(baselines));
        case_objs.push(JsonValue::Object(cm));
    }

    let mut root = BTreeMap::new();
    root.insert("catalog_size".into(), JsonValue::Int(catalog.len() as i64));
    root.insert("num_cases".into(), JsonValue::Int(case_objs.len() as i64));
    root.insert("tools".into(), JsonValue::Array(tool_objs));
    root.insert("cases".into(), JsonValue::Array(case_objs));

    // Validate all expected tool IDs exist in catalog
    let valid_ids: BTreeSet<&str> = catalog.iter().map(|t| t.id.as_str()).collect();
    for c in &cases {
        for id in c
            .required_tools
            .iter()
            .chain(c.prerequisite_tools.iter())
            .chain(c.forbidden_tools.iter())
        {
            if !valid_ids.contains(id.as_str()) {
                return Err(LatticeError::InvalidConfig {
                    message: format!("case `{}` references unknown tool `{id}`", c.name),
                });
            }
        }
    }

    let serialized = JsonValue::Object(root).to_canonical_json();
    fs::write(out_path, serialized).map_err(|e| LatticeError::InvalidConfig {
        message: format!("write {out_path}: {e}"),
    })?;
    println!(
        "Exported Plan 1 bundle: {} tools, {} cases -> {}",
        catalog.len(),
        cases.len(),
        out_path
    );
    Ok(())
}
