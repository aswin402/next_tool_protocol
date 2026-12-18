//! Real-World Embedder Head-to-Head, Unified State Persistence & Live 1.2B SLM
//! Zero-Lexical-Overlap Human Paraphrase Evaluation (`v0.0.5`).

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use crate::bench::{build_benchmark_scenarios, build_realistic_catalog};
use crate::compiler::{canonicalize_and_validate, compile_tool, resolve_tool_id, CompileOptions};
use crate::embedders::{OllamaNeuralEmbedder, SemanticConceptEmbedder};
use crate::error::Result;
use crate::goldilocks::{GoldilocksConfig, GoldilocksOptimizer};
use crate::graph::ToolTransitionGraph;
use crate::harness::ToolLattice;
use crate::index::{FieldWeights, HybridToolIndex, SemanticEmbedder, SubwordHashEmbedder};
use crate::live_eval::{ollama_chat, ChatMessage};
use crate::logic::LogicEngine;
use crate::registry::ToolRegistry;
use crate::types::{ContextBudget, JsonValue, ToolDescriptor, WorldState};

struct ParaphraseCase {
    name: &'static str,
    query: &'static str,
    expected_tools: &'static [&'static str],
    target_tool: &'static str,
    required_prereqs: &'static [&'static str],
    forbidden_tools: &'static [&'static str],
    world_preds: &'static [&'static str],
    max_turns: usize,
}

fn build_paraphrase_cases() -> Vec<ParaphraseCase> {
    vec![
        ParaphraseCase {
            name: "para_umbrella_paris",
            query: "Will I need an umbrella in Paris tomorrow?",
            expected_tools: &["weather.get_forecast"],
            target_tool: "weather.get_forecast",
            required_prereqs: &[],
            forbidden_tools: &["web.search", "shell.exec"],
            world_preds: &["env:network"],
            max_turns: 2,
        },
        ParaphraseCase {
            name: "para_money_back_refund",
            query: "Give the buyer their money back on ORD-4821 for 2500 cents because the item arrived cracked.",
            expected_tools: &["orders.get_order", "orders.refund_order"],
            target_tool: "orders.refund_order",
            required_prereqs: &["orders.get_order"],
            forbidden_tools: &["mail.send_email"],
            world_preds: &["env:network"],
            max_turns: 3,
        },
        ParaphraseCase {
            name: "para_crashloop_pod",
            query: "Why did api-7f9b crashloop in prod?",
            expected_tools: &["k8s.pod_logs"],
            target_tool: "k8s.pod_logs",
            required_prereqs: &[],
            forbidden_tools: &["docker.logs", "git.log"],
            world_preds: &["env:kubeconfig", "env:docker"],
            max_turns: 2,
        },
        ParaphraseCase {
            name: "para_chat_room_deploy",
            query: "Let the team chat room #releases know that v2.4 shipped.",
            expected_tools: &["slack.post_message"],
            target_tool: "slack.post_message",
            required_prereqs: &[],
            forbidden_tools: &["mail.send_email"],
            world_preds: &["env:network"],
            max_turns: 2,
        },
        ParaphraseCase {
            name: "para_electronic_memo",
            query: "Send an electronic memo to legal@acme.com about Q4 audit readiness.",
            expected_tools: &["mail.send_email"],
            target_tool: "mail.send_email",
            required_prereqs: &[],
            forbidden_tools: &["slack.post_message"],
            world_preds: &["env:network"],
            max_turns: 2,
        },
        ParaphraseCase {
            name: "para_signed_changelog",
            query: "Put up our signed changelog v2.4.0 saying Bugfixes for customers.",
            expected_tools: &[
                "ci.verify_pipeline",
                "vault.unlock_signing_key",
                "docs.publish_release_notes",
            ],
            target_tool: "docs.publish_release_notes",
            required_prereqs: &["ci.verify_pipeline", "vault.unlock_signing_key"],
            forbidden_tools: &["github.create_pr", "slack.post_message"],
            world_preds: &["env:network"],
            max_turns: 4,
        },
        ParaphraseCase {
            name: "para_compiler_typecheck",
            query: "Check compiler type warnings in src/parser.rs.",
            expected_tools: &["code.lsp_diagnostics"],
            target_tool: "code.lsp_diagnostics",
            required_prereqs: &[],
            forbidden_tools: &["shell.exec"],
            world_preds: &["env:git_repo"],
            max_turns: 2,
        },
        ParaphraseCase {
            name: "para_regex_occurrences",
            query: "Find every regex occurrence of SELECT across local source files.",
            expected_tools: &["code.grep_files"],
            target_tool: "code.grep_files",
            required_prereqs: &[],
            forbidden_tools: &["postgres.query_sql", "web.search"],
            world_preds: &["env:git_repo", "env:network", "db:postgres_connected"],
            max_turns: 2,
        },
        ParaphraseCase {
            name: "para_upload_merge_review",
            query: "Upload my local git branch and open a GitHub pull request merge review.",
            expected_tools: &[
                "github.authenticate",
                "git.commit",
                "git.push",
                "github.create_pr",
            ],
            target_tool: "github.create_pr",
            required_prereqs: &["github.authenticate", "git.commit", "git.push"],
            forbidden_tools: &["github.search_issues"],
            world_preds: &["env:git_repo", "env:network"],
            max_turns: 5,
        },
        ParaphraseCase {
            name: "para_runtime_traceback",
            query: "Inspect unhandled runtime traceback exceptions in billing service.",
            expected_tools: &["sentry.search_issues"],
            target_tool: "sentry.search_issues",
            required_prereqs: &[],
            forbidden_tools: &["github.search_issues", "jira.search_issues"],
            world_preds: &["env:network"],
            max_turns: 2,
        },
    ]
}

struct EmbedderScore {
    label: &'static str,
    dim: usize,
    orig_rec: f64,
    orig_prec: f64,
    orig_f1: f64,
    orig_trap: f64,
    para_rec: f64,
    para_prec: f64,
    para_f1: f64,
    para_trap: f64,
    build_ms: f64,
    p50_us: f64,
}

fn evaluate_embedder(
    label: &'static str,
    dim: usize,
    embedder: Box<dyn SemanticEmbedder>,
    para_cases: &[ParaphraseCase],
) -> EmbedderScore {
    let mut lattice = ToolLattice::new("/workspace").with_embedder(embedder);
    for t in build_realistic_catalog(500) {
        let _ = lattice.register_tool(t);
    }
    let t_b0 = Instant::now();
    lattice.rebuild_index();
    let build_ms = t_b0.elapsed().as_secs_f64() * 1_000.0;

    let budget = ContextBudget::slm_8k();
    let orig_scenarios = build_benchmark_scenarios();

    let mut orig_rec = 0.0;
    let mut orig_prec = 0.0;
    let mut orig_f1 = 0.0;
    let mut orig_traps = 0usize;
    let mut orig_forb = 0usize;
    let mut latencies_us = Vec::new();

    for sc in &orig_scenarios {
        let t0 = Instant::now();
        let Ok(plan) = lattice.plan_turn(sc.query, &sc.world, budget, None) else {
            continue;
        };
        latencies_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        let sel: BTreeSet<&str> = plan.working_set.tool_ids().into_iter().collect();
        let req: BTreeSet<&str> = sc
            .required_tools
            .iter()
            .chain(sc.prerequisite_tools.iter())
            .copied()
            .collect();
        let hits = req.intersection(&sel).count() as f64;
        let rec = hits / (req.len().max(1) as f64);
        let prec = if sel.is_empty() {
            0.0
        } else {
            hits / (sel.len() as f64)
        };
        let f1 = if rec + prec > 1e-9 {
            2.0 * rec * prec / (rec + prec)
        } else {
            0.0
        };
        orig_rec += rec;
        orig_prec += prec;
        orig_f1 += f1;
        for f in &sc.forbidden_tools {
            orig_forb += 1;
            if sel.contains(f) {
                orig_traps += 1;
            }
        }
    }

    let mut para_rec = 0.0;
    let mut para_prec = 0.0;
    let mut para_f1 = 0.0;
    let mut para_traps = 0usize;
    let mut para_forb = 0usize;

    for c in para_cases {
        let world = WorldState::new().with_predicates(c.world_preds);
        let t0 = Instant::now();
        let Ok(plan) = lattice.plan_turn(c.query, &world, budget, None) else {
            continue;
        };
        latencies_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        let sel: BTreeSet<&str> = plan.working_set.tool_ids().into_iter().collect();
        let req: BTreeSet<&str> = c.expected_tools.iter().copied().collect();
        let hits = req.intersection(&sel).count() as f64;
        let rec = hits / (req.len().max(1) as f64);
        let prec = if sel.is_empty() {
            0.0
        } else {
            hits / (sel.len() as f64)
        };
        let f1 = if rec + prec > 1e-9 {
            2.0 * rec * prec / (rec + prec)
        } else {
            0.0
        };
        para_rec += rec;
        para_prec += prec;
        para_f1 += f1;
        for f in c.forbidden_tools {
            para_forb += 1;
            if sel.contains(f) {
                para_traps += 1;
            }
        }
    }

    latencies_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50_us = latencies_us
        .get(latencies_us.len() / 2)
        .copied()
        .unwrap_or(0.0);

    let no = orig_scenarios.len().max(1) as f64;
    let np = para_cases.len().max(1) as f64;
    EmbedderScore {
        label,
        dim,
        orig_rec: orig_rec / no * 100.0,
        orig_prec: orig_prec / no * 100.0,
        orig_f1: orig_f1 / no * 100.0,
        orig_trap: orig_traps as f64 / orig_forb.max(1) as f64 * 100.0,
        para_rec: para_rec / np * 100.0,
        para_prec: para_prec / np * 100.0,
        para_f1: para_f1 / np * 100.0,
        para_trap: para_traps as f64 / para_forb.max(1) as f64 * 100.0,
        build_ms,
        p50_us,
    }
}

/// REAL-WORLD TEST I (`just eval-embedders`):
/// Head-to-head comparison of `SubwordHashEmbedder` (128-D) vs. `SemanticConceptEmbedder`
/// (256-D) on BOTH the original 18-scenario 500-tool suite AND 10 hard zero-lexical-overlap
/// human paraphrases + unified learned-state persistence verification!
pub fn run_embedder_comparison_benchmark(ollama_host: Option<&str>, embed_model: Option<&str>) -> Result<()> {
    let para_cases = build_paraphrase_cases();

    let s_sub = evaluate_embedder(
        "1. SubwordHashEmbedder (128-D CountSketch)",
        128,
        Box::new(SubwordHashEmbedder),
        &para_cases,
    );
    let s_con = evaluate_embedder(
        "2. SemanticConceptEmbedder (256-D Concept+Subword)",
        256,
        Box::new(SemanticConceptEmbedder),
        &para_cases,
    );

    println!("===========================================================================================================================");
    println!(" PLUGGABLE EMBEDDER HEAD-TO-HEAD BENCHMARK (500-tool catalog, Original-18 + 10 Hard Zero-Overlap Human Paraphrases)");
    println!("===========================================================================================================================");
    println!(
        "  {:<50} | {:>4} | {:>17} | {:>17} | {:>8} | {:>7}",
        "Embedder", "Dim", "Orig-18 (R/F1/Tr)", "Para-10 (R/F1/Tr)", "Buildms", "P50(us)"
    );
    println!("  {}", "-".repeat(118));
    for s in [&s_sub, &s_con] {
        println!(
            "  {:<50} | {:>4} | {:>5.1}/{:>5.1}/{:>4.1}% | {:>5.1}/{:>5.1}/{:>4.1}% | {:>8.2} | {:>7.0}",
            s.label,
            s.dim,
            s.orig_rec,
            s.orig_f1,
            s.orig_trap,
            s.para_rec,
            s.para_f1,
            s.para_trap,
            s.build_ms,
            s.p50_us
        );
    }

    // Optional live Ollama neural embedding probe if host/model supplied
    if let (Some(h), Some(m)) = (ollama_host, embed_model) {
        let neural = OllamaNeuralEmbedder::new(h, m);
        match neural.probe_dimension() {
            Some(d) => println!(
                "\n  Live OllamaNeuralEmbedder (`{m}` @ `{h}`): ACTIVE (dim={d})"
            ),
            None => println!(
                "\n  Live OllamaNeuralEmbedder (`{m}` @ `{h}`): endpoint unavailable or model has no embed capability -> graceful fallback to SemanticConceptEmbedder (256-D)"
            ),
        }
    }

    // Verify unified learned-state persistence (OnlineToolAligner + ToolTransitionGraph!)
    let mut lat_a = ToolLattice::new("/workspace").with_embedder(Box::new(SemanticConceptEmbedder));
    for t in build_realistic_catalog(100) {
        let _ = lat_a.register_tool(t);
    }
    lat_a.record_selection_feedback(
        "ping shiproom canary green",
        "slack.post_message",
        true,
        &["mail.send_email"],
    );
    lat_a.graph.add_prior_edge("fs.edit_hashline", "shell.run_tests", 5.0);
    for _ in 0..5 {
        lat_a.graph.record_outcome(Some("fs.read_file"), "jira.search_issues", false);
    }
    let state_json = lat_a.export_learned_state_json();

    let mut lat_b = ToolLattice::new("/workspace").with_embedder(Box::new(SemanticConceptEmbedder));
    for t in build_realistic_catalog(100) {
        let _ = lat_b.register_tool(t);
    }
    lat_b.import_learned_state_json(&state_json)?;

    let circuit_preserved = lat_b.graph.is_circuit_open("jira.search_issues");
    let markov_preserved =
        lat_b.graph.transition_prior(Some("fs.edit_hashline"), "shell.run_tests") > 0.5;
    let world = WorldState::new().with_predicates(&["env:network"]);
    let restored_plan = lat_b.plan_turn(
        "ping shiproom hotfix done",
        &world,
        ContextBudget::slm_4k(),
        None,
    )?;
    let aligner_preserved = restored_plan
        .working_set
        .tool_ids()
        .contains(&"slack.post_message");

    println!(
        "\n  Unified Learned-State Persistence ({} bytes JSON): circuit_breaker={} | markov_prior={} | online_aligner={}",
        state_json.len(),
        circuit_preserved,
        markov_preserved,
        aligner_preserved
    );
    println!(
        "  Paraphrase-10 F1 Lift (`SubwordHash` -> `SemanticConcept`): {:.1}% -> {:.1}% ({:+.1} pp)",
        s_sub.para_f1,
        s_con.para_f1,
        s_con.para_f1 - s_sub.para_f1
    );
    let _ = (s_sub.orig_prec, s_con.orig_prec, s_sub.para_prec, s_con.para_prec);
    Ok(())
}

/// REAL-WORLD LIVE TEST J (`just eval-live-paraphrase`):
/// Live 1.2B Ollama SLM tested head-to-head on 6 HARD Zero-Lexical-Overlap Human
/// Paraphrase Tasks out of 500 tools:
///   1. `NaiveTopK-10` (flat BM25)
///   2. `ToolLattice + SubwordHash (128-D)`
///   3. `ToolLattice + SemanticConcept (256-D)`
pub fn run_live_paraphrase_slm_eval(model: &str, host: &str) -> Result<()> {
    let catalog = build_realistic_catalog(500);
    let mut registry = ToolRegistry::new();
    for t in catalog {
        let _ = registry.register(t);
    }
    let approved = registry.approved_tools();
    let by_id: BTreeMap<&str, &ToolDescriptor> =
        approved.iter().map(|t| (t.id.as_str(), *t)).collect();

    let sub_emb = SubwordHashEmbedder;
    let con_emb = SemanticConceptEmbedder;
    let idx_sub = HybridToolIndex::build(&approved, &sub_emb, FieldWeights::default());
    let idx_con = HybridToolIndex::build(&approved, &con_emb, FieldWeights::default());
    let graph = ToolTransitionGraph::new();
    let opt = GoldilocksOptimizer::new(GoldilocksConfig::default(), LogicEngine::default());
    let compile_opts = CompileOptions::default();
    let budget = ContextBudget::slm_8k();
    let empty_prev = BTreeSet::new();

    // First 6 brutal zero-lexical-overlap human paraphrase tasks (incl. 2-step & 3-step chains!)
    let tasks: Vec<ParaphraseCase> = build_paraphrase_cases().into_iter().take(6).collect();

    let regimes = [
        ("1. NaiveTopK-10 (BM25, Native)", 0usize),
        ("2. ToolLattice + SubwordHash (128-D)", 1usize),
        ("3. ToolLattice + SemanticConcept (256-D)", 2usize),
    ];

    let mut summary_rows = Vec::new();

    for (label, mode) in regimes {
        println!("\n--- Live Paraphrase Regime: {label} (model `{model}`, 500 tools) ---");
        let mut done_cnt = 0usize;
        let mut t1_cnt = 0usize;
        let mut trap_cnt = 0usize;
        let mut tok_sum = 0usize;
        let mut ms_sum = 0.0f64;

        for task in &tasks {
            let mut world = WorldState::new().with_predicates(task.world_preds);
            let (static_descs, lattice_plan) = match mode {
                0 => {
                    let top = idx_sub.naive_bm25_top_k(task.query, 10);
                    let list: Vec<&ToolDescriptor> = top
                        .iter()
                        .filter_map(|(id, _)| by_id.get(id.as_str()).copied())
                        .collect();
                    (list, None)
                }
                1 => {
                    let plan = opt.select(
                        task.query,
                        &approved,
                        &idx_sub,
                        &sub_emb,
                        &graph,
                        &world,
                        budget,
                        None,
                        &empty_prev,
                        |t| {
                            idx_sub
                                .compact_tokens(&t.id)
                                .unwrap_or_else(|| compile_tool(t, compile_opts).compact_tokens)
                        },
                    );
                    (Vec::new(), Some(plan))
                }
                _ => {
                    let plan = opt.select(
                        task.query,
                        &approved,
                        &idx_con,
                        &con_emb,
                        &graph,
                        &world,
                        budget,
                        None,
                        &empty_prev,
                        |t| {
                            idx_con
                                .compact_tokens(&t.id)
                                .unwrap_or_else(|| compile_tool(t, compile_opts).compact_tokens)
                        },
                    );
                    (Vec::new(), Some(plan))
                }
            };

            let sys = if mode == 0 {
                "You are a helpful AI agent. Use the provided tools to complete the user's request.".to_string()
            } else {
                "You are an executable AI agent with live tool access. Never refuse a request when tools are provided. Always invoke one of the currently available tools immediately; multi-step workflows unlock the next tool automatically after prerequisites succeed.".to_string()
            };

            let init_user = match &lattice_plan {
                Some(plan) => {
                    let f = plan.ready_frontier(&by_id, &world);
                    if f.locked_goal_ids.is_empty() {
                        task.query.to_string()
                    } else {
                        format!(
                            "{}\n\n[Workflow Step 1: invoke a currently available prerequisite tool ({}) now; the next step unlocks automatically once it succeeds.]",
                            task.query,
                            f.ready_tool_ids.join(", ")
                        )
                    }
                }
                None => task.query.to_string(),
            };

            let mut messages = vec![
                ChatMessage {
                    role: "system".into(),
                    content: sys,
                },
                ChatMessage {
                    role: "user".into(),
                    content: init_user,
                },
            ];

            let mut executed_prereqs = BTreeSet::new();
            let mut completed = false;
            let mut t1_ok = false;
            let mut trap = false;
            let mut t_tok = 0usize;
            let mut t_ms = 0.0f64;
            let mut trace = Vec::new();

            for turn in 1..=task.max_turns {
                let active_descs: Vec<&ToolDescriptor> = match &lattice_plan {
                    Some(plan) => {
                        let f = plan.ready_frontier(&by_id, &world);
                        f.ready_tool_ids
                            .iter()
                            .filter_map(|id| by_id.get(id.as_str()).copied())
                            .collect()
                    }
                    None => static_descs.clone(),
                };
                let resp = match ollama_chat(host, model, &messages, Some(&active_descs), 8192, 220)
                {
                    Ok(r) => r,
                    Err(e) => {
                        trace.push(format!("T{turn}: ERR({e})"));
                        break;
                    }
                };
                t_tok += resp.prompt_tokens;
                t_ms += resp.wall_ms;

                if resp.tool_calls.is_empty() {
                    trace.push(format!("T{turn}: NO_TOOL_CALL"));
                    messages.push(ChatMessage {
                        role: "assistant".into(),
                        content: resp.content,
                    });
                    messages.push(ChatMessage {
                        role: "user".into(),
                        content: "Invoke the exact ready tool needed now.".into(),
                    });
                    continue;
                }

                let active_ids: Vec<&str> = active_descs.iter().map(|t| t.id.as_str()).collect();
                let mut fb = Vec::new();
                let mut called_strs = Vec::new();

                for call in &resp.tool_calls {
                    let resolved = if mode > 0 {
                        resolve_tool_id(&call.tool_id, &active_ids)
                            .unwrap_or(call.tool_id.as_str())
                            .to_string()
                    } else {
                        call.tool_id.clone()
                    };
                    trace.push(format!("T{turn}: {resolved}"));
                    called_strs.push(format!(
                        "{{\"tool\":\"{resolved}\",\"args\":{}}}",
                        JsonValue::Object(call.args.clone()).to_canonical_json()
                    ));
                    if task.forbidden_tools.iter().any(|f| *f == resolved) {
                        trap = true;
                    }
                    if turn == 1 {
                        let ok_first = if task.required_prereqs.is_empty() {
                            resolved == task.target_tool
                        } else {
                            task.required_prereqs.iter().any(|p| *p == resolved)
                        };
                        if ok_first {
                            t1_ok = true;
                        }
                    }
                    let Some(&desc) = by_id.get(resolved.as_str()) else {
                        fb.push(format!("ERROR: unknown tool '{resolved}'"));
                        continue;
                    };
                    if mode > 0 {
                        if let Err(e) = canonicalize_and_validate(desc, &call.args, "/workspace") {
                            fb.push(format!("VALIDATION_ERROR: {e}"));
                            continue;
                        }
                    }
                    let missing: Vec<&str> = desc
                        .preconditions
                        .iter()
                        .filter(|p| !world.has(p))
                        .map(String::as_str)
                        .collect();
                    if !missing.is_empty() {
                        fb.push(format!("PRECONDITION_ERROR: missing [{}]", missing.join(", ")));
                        continue;
                    }
                    world.apply_effects(&desc.add_effects, &desc.del_effects);
                    if task.required_prereqs.iter().any(|p| *p == desc.id) {
                        executed_prereqs.insert(desc.id.clone());
                    }
                    fb.push(format!("OK {} -> {:?}", desc.id, desc.add_effects));
                    if desc.id == task.target_tool
                        && task.required_prereqs.iter().all(|p| executed_prereqs.contains(*p))
                    {
                        completed = true;
                    }
                }
                if completed {
                    break;
                }
                messages.push(ChatMessage {
                    role: "assistant".into(),
                    content: called_strs.join("\n"),
                });
                let next_hint = match &lattice_plan {
                    Some(plan) => {
                        let nf = plan.ready_frontier(&by_id, &world);
                        format!(
                            "Tool results:\n{}\nNext ready tool(s): [{}]. Invoke now.",
                            fb.join("\n"),
                            nf.ready_tool_ids.join(", ")
                        )
                    }
                    None => format!("Tool results:\n{}\nContinue.", fb.join("\n")),
                };
                messages.push(ChatMessage {
                    role: "user".into(),
                    content: next_hint,
                });
            }

            if completed {
                done_cnt += 1;
            }
            if t1_ok {
                t1_cnt += 1;
            }
            if trap {
                trap_cnt += 1;
            }
            tok_sum += t_tok;
            ms_sum += t_ms;
            println!(
                "  [{:<24}] {:<4} | T1={:<3} | Trap={:<3} | tok={:>5} | {:>6.0}ms | {}",
                task.name,
                if completed { "PASS" } else { "FAIL" },
                if t1_ok { "OK" } else { "NO" },
                if trap { "YES" } else { "no" },
                t_tok,
                t_ms,
                trace.join(" ; ")
            );
        }

        let n = tasks.len().max(1) as f64;
        summary_rows.push((
            label,
            done_cnt as f64 / n * 100.0,
            t1_cnt as f64 / n * 100.0,
            trap_cnt as f64 / n * 100.0,
            tok_sum as f64 / n,
            ms_sum / n,
        ));
    }

    println!("\n=========================================================================================================");
    println!(" LIVE 1.2B SLM ZERO-LEXICAL-OVERLAP PARAPHRASE SUMMARY (500-tool catalog, 6 messy human prompts)");
    println!("=========================================================================================================");
    println!(
        "{:<44} | {:>7} | {:>7} | {:>6} | {:>10} | {:>9}",
        "Regime", "Done%", "Turn1%", "Trap%", "PromptTok", "Wall(ms)"
    );
    println!("{}", "-".repeat(96));
    for (label, d, t1, tr, tok, ms) in summary_rows {
        println!(
            "{:<44} | {:>6.1}% | {:>6.1}% | {:>5.1}% | {:>10.0} | {:>9.0}",
            label, d, t1, tr, tok, ms
        );
    }
    Ok(())
}
