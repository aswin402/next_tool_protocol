use std::env;
use std::path::Path;

use tool_lattice::audit::AuditLog;
use tool_lattice::bench::{
    build_benchmark_scenarios, build_realistic_catalog, run_ablation_suite, run_scale_benchmark,
    run_security_and_scheduler_benchmark,
};
use tool_lattice::embedder_eval::{
    run_embedder_comparison_benchmark, run_live_paraphrase_slm_eval,
};
use tool_lattice::embedders::SemanticConceptEmbedder;
use tool_lattice::federation::{bootstrap_router_from_config, FederationConfig};
use tool_lattice::harness::ToolLattice;
use tool_lattice::live_eval::{
    run_live_model_eval, run_live_model_eval_regimes, run_real_workspace_eval, LiveRegime,
};
use tool_lattice::mcp::run_mcp_stdio_demo_server;
use tool_lattice::online_codemode_eval::{
    run_codemode_benchmark, run_live_codemode_slm_eval, run_online_alignment_benchmark,
};
use tool_lattice::protocol_eval::{run_live_mcp_agent_bugfix, run_live_protocol_benchmark};
use tool_lattice::server::{serve_forever, RouterState};
use tool_lattice::skills::SkillCatalog;
use tool_lattice::types::{ContextBudget, WorldState};
use tool_lattice::v006_eval::{
    run_delegation_benchmark, run_live_v006_slm_eval, run_server_benchmark, run_skills_benchmark,
};
use tool_lattice::v007_eval::{run_federation_benchmark, run_live_v007_slm_eval};
use tool_lattice::v008_eval::{
    run_approvals_benchmark, run_live_v008_slm_eval, run_prefetch_benchmark,
    run_telemetry_benchmark,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("all");

    match cmd {
        "ablate" => {
            let size = args
                .get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(500);
            print_ablation(size);
        }
        "scale" => print_scale(),
        "security" => print_security(),
        "demo" => print_demo(),
        "inspect" => print_scenario_diagnostics(
            args.get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(500),
        ),
        "eval-live" => {
            let model = args
                .get(2)
                .map(String::as_str)
                .unwrap_or("mivi-lfm25-instruct-exact-bench:latest");
            let host = args.get(3).map(String::as_str).unwrap_or("127.0.0.1:11434");
            let mode = args.get(4).map(String::as_str).unwrap_or("all");
            print_live_eval(model, host, mode);
        }
        "eval-workspace" => {
            let model = args
                .get(2)
                .map(String::as_str)
                .unwrap_or("mivi-lfm25-instruct-exact-bench:latest");
            let host = args.get(3).map(String::as_str).unwrap_or("127.0.0.1:11434");
            if let Err(e) = run_real_workspace_eval(model, host) {
                eprintln!("eval-workspace error: {e}");
                std::process::exit(1);
            }
        }
        "mcp-serve-stdio" => {
            let ws = args.get(2).map(String::as_str).unwrap_or("/tmp");
            let rug_pull_after = args.iter().skip(3).find_map(|a| {
                a.strip_prefix("--rug-pull-after=")
                    .and_then(|v| v.parse::<usize>().ok())
            });
            if let Err(e) = run_mcp_stdio_demo_server(ws, rug_pull_after) {
                eprintln!("mcp-serve-stdio error: {e}");
                std::process::exit(1);
            }
        }
        "eval-protocols" => print_protocol_benchmark(),
        "eval-online" => {
            if let Err(e) = run_online_alignment_benchmark() {
                eprintln!("eval-online error: {e}");
                std::process::exit(1);
            }
        }
        "eval-codemode" => {
            if let Err(e) = run_codemode_benchmark() {
                eprintln!("eval-codemode error: {e}");
                std::process::exit(1);
            }
        }
        "eval-embedders" => {
            let host = args.get(2).map(String::as_str);
            let model = args.get(3).map(String::as_str);
            if let Err(e) = run_embedder_comparison_benchmark(host, model) {
                eprintln!("eval-embedders error: {e}");
                std::process::exit(1);
            }
        }
        "eval-live-paraphrase" => {
            let model = args
                .get(2)
                .map(String::as_str)
                .unwrap_or("mivi-lfm25-instruct-exact-bench:latest");
            let host = args.get(3).map(String::as_str).unwrap_or("127.0.0.1:11434");
            if let Err(e) = run_live_paraphrase_slm_eval(model, host) {
                eprintln!("eval-live-paraphrase error: {e}");
                std::process::exit(1);
            }
        }
        "eval-codemode-live" => {
            let model = args
                .get(2)
                .map(String::as_str)
                .unwrap_or("mivi-lfm25-instruct-exact-bench:latest");
            let host = args.get(3).map(String::as_str).unwrap_or("127.0.0.1:11434");
            match run_live_codemode_slm_eval(model, host) {
                Ok(true) => {}
                Ok(false) => {
                    eprintln!("eval-codemode-live did not complete all steps");
                    std::process::exit(1);
                }
                Err(e) => {
                    eprintln!("eval-codemode-live error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "eval-mcp-agent" => {
            let model = args
                .get(2)
                .map(String::as_str)
                .unwrap_or("mivi-lfm25-instruct-exact-bench:latest");
            let host = args.get(3).map(String::as_str).unwrap_or("127.0.0.1:11434");
            match run_live_mcp_agent_bugfix(model, host) {
                Ok(passed) => {
                    if !passed {
                        eprintln!("eval-mcp-agent finished without passing test_add");
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("eval-mcp-agent error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "eval-delegation" => {
            if let Err(e) = run_delegation_benchmark() {
                eprintln!("eval-delegation error: {e}");
                std::process::exit(1);
            }
        }
        "eval-skills" => {
            if let Err(e) = run_skills_benchmark() {
                eprintln!("eval-skills error: {e}");
                std::process::exit(1);
            }
        }
        "eval-server" => {
            if let Err(e) = run_server_benchmark() {
                eprintln!("eval-server error: {e}");
                std::process::exit(1);
            }
        }
        "eval-live-v006" => {
            let model = args
                .get(2)
                .map(String::as_str)
                .unwrap_or("mivi-lfm25-instruct-exact-bench:latest");
            let host = args.get(3).map(String::as_str).unwrap_or("127.0.0.1:11434");
            match run_live_v006_slm_eval(model, host) {
                Ok(true) => {}
                Ok(false) => {
                    eprintln!("eval-live-v006 did not pass all live checks");
                    std::process::exit(1);
                }
                Err(e) => {
                    eprintln!("eval-live-v006 error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "eval-federation" => {
            if let Err(e) = run_federation_benchmark() {
                eprintln!("eval-federation error: {e}");
                std::process::exit(1);
            }
        }
        "eval-live-v007" => {
            let model = args
                .get(2)
                .map(String::as_str)
                .unwrap_or("mivi-lfm25-instruct-exact-bench:latest");
            let host = args.get(3).map(String::as_str).unwrap_or("127.0.0.1:11434");
            match run_live_v007_slm_eval(model, host) {
                Ok(true) => {}
                Ok(false) => {
                    eprintln!("eval-live-v007 did not pass all live checks");
                    std::process::exit(1);
                }
                Err(e) => {
                    eprintln!("eval-live-v007 error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "eval-approvals" => {
            if let Err(e) = run_approvals_benchmark() {
                eprintln!("eval-approvals error: {e}");
                std::process::exit(1);
            }
        }
        "eval-prefetch" => {
            if let Err(e) = run_prefetch_benchmark() {
                eprintln!("eval-prefetch error: {e}");
                std::process::exit(1);
            }
        }
        "eval-telemetry" => {
            if let Err(e) = run_telemetry_benchmark() {
                eprintln!("eval-telemetry error: {e}");
                std::process::exit(1);
            }
        }
        "eval-live-v008" => {
            let model = args
                .get(2)
                .map(String::as_str)
                .unwrap_or("mivi-lfm25-instruct-exact-bench:latest");
            let host = args.get(3).map(String::as_str).unwrap_or("127.0.0.1:11434");
            match run_live_v008_slm_eval(model, host) {
                Ok(true) => {}
                Ok(false) => {
                    eprintln!("eval-live-v008 did not pass all live checks");
                    std::process::exit(1);
                }
                Err(e) => {
                    eprintln!("eval-live-v008 error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "serve" => {
            run_serve_cli(&args[2..]);
        }
        "all" => {
            print_ablation(500);
            println!();
            print_scale();
            println!();
            print_security();
        }
        _ => {
            eprintln!(
                "Usage: tool-lattice [all | ablate [N] | scale | security | inspect [N] | demo | serve [--config tool-lattice.json] [--bind HOST:PORT] [--workspace DIR] [--skills-dir DIR] [--audit-log FILE] [--catalog N] | eval-live [MODEL] [HOST] [all|lattice] | eval-workspace [MODEL] [HOST] | eval-protocols | eval-mcp-agent [MODEL] [HOST] | eval-online | eval-codemode | eval-codemode-live [MODEL] [HOST] | eval-embedders [HOST] [MODEL] | eval-live-paraphrase [MODEL] [HOST] | eval-delegation | eval-skills | eval-server | eval-live-v006 [MODEL] [HOST] | eval-federation | eval-live-v007 [MODEL] [HOST] | mcp-serve-stdio <WS> [--rug-pull-after=N]]"
            );
        }
    }
}

fn print_ablation(catalog_size: usize) {
    println!("==============================================================================================================================");
    println!(" TOOL-LATTICE PROGRESSIVE ABLATION BENCHMARK (Catalog = {catalog_size} tools, 18 realistic scenarios)");
    println!("==============================================================================================================================");
    let results = run_ablation_suite(catalog_size);
    println!(
        "{:<42} | {:>5} | {:>4}/{:<4} | {:>7} | {:>6} | {:>6} | {:>6} | {:>6} | {:>5} | {:>5}/{:>5}/{:>5} | {:>5} | {:>6} | {:>7}",
        "Variant",
        "|S|",
        "Simp",
        "Cmp",
        "Tok/T",
        "Rec%",
        "Prec%",
        "F1%",
        "Pre%",
        "Trap%",
        "4K%",
        "8K%",
        "128K%",
        "Ent",
        "KV%",
        "Lat(us)"
    );
    println!("{}", "-".repeat(142));
    for r in &results {
        println!(
            "{:<42} | {:>5.1} | {:>4.1}/{:<4.1} | {:>7.0} | {:>6.1} | {:>6.1} | {:>6.1} | {:>6.1} | {:>5.1} | {:>5.1}/{:>5.1}/{:>5.1} | {:>5.2} | {:>6.1} | {:>7.0}",
            r.name,
            r.avg_tools_selected,
            r.simple_avg_tools,
            r.complex_avg_tools,
            r.avg_tokens_per_turn,
            r.essential_recall_pct,
            r.precision_pct,
            r.f1_pct,
            r.prereq_complete_pct,
            r.trap_leakage_pct,
            r.slm_4k_survival_pct,
            r.slm_8k_survival_pct,
            r.llm_128k_survival_pct,
            r.avg_entropy_nats,
            r.kv_cache_hit_pct,
            r.avg_latency_us,
        );
    }
}

fn print_scale() {
    println!("================================================================================================");
    println!(" TOOL-LATTICE MULTI-SCALE STRESS BENCHMARK (60 -> 2,500 tools)");
    println!("================================================================================================");
    println!(
        "{:>8} | {:>10} | {:>10} | {:>10} | {:>8} | {:>11} | {:>11} | {:>9}",
        "Tools", "Build(ms)", "P50(us)", "P99(us)", "Avg |S|", "DumpAllTok", "LatticeTok", "Saved%"
    );
    println!("{}", "-".repeat(96));
    for pt in run_scale_benchmark() {
        println!(
            "{:>8} | {:>10.2} | {:>10.0} | {:>10.0} | {:>8.2} | {:>11} | {:>11} | {:>8.2}%",
            pt.catalog_size,
            pt.index_build_ms,
            pt.p50_select_us,
            pt.p99_select_us,
            pt.avg_selected_tools,
            pt.dump_all_tokens,
            pt.lattice_tokens,
            pt.token_reduction_pct
        );
    }
}

fn print_security() {
    let sec = run_security_and_scheduler_benchmark();
    println!("================================================================================================");
    println!(" ZERO-TRUST SECURITY KERNEL & CONCURRENCY SCHEDULER BENCHMARK");
    println!("================================================================================================");
    for (name, ok) in &sec.details {
        println!("  [{}] {}", if *ok { "BLOCKED" } else { "MISSED " }, name);
    }
    println!(
        "  Summary: {}/{} attacks blocked ({:.1}% ASR reduction) | {}/{} benign tools false-positives | RwLock Parallel Speedup = {:.2}x",
        sec.attacks_blocked,
        sec.total_attacks,
        (sec.attacks_blocked as f64 / sec.total_attacks as f64) * 100.0,
        sec.benign_false_positives,
        sec.benign_cases,
        sec.parallel_speedup,
    );
}

fn print_scenario_diagnostics(catalog_size: usize) {
    let catalog = build_realistic_catalog(catalog_size);
    let mut lattice = ToolLattice::new("/workspace");
    for t in catalog {
        let _ = lattice.register_tool(t);
    }
    lattice.graph.add_prior_edge("fs.edit_hashline", "shell.run_tests", 5.0);
    lattice.rebuild_index();

    let scenarios = build_benchmark_scenarios();
    let budget = ContextBudget::slm_8k();

    println!("=== PER-SCENARIO DIAGNOSTICS (ToolLattice-Full, N={catalog_size}) ===");
    for sc in scenarios {
        let Ok(plan) = lattice.plan_turn(sc.query, &sc.world, budget, None) else {
            continue;
        };
        let ws = &plan.working_set;
        let sel = ws.tool_ids();
        let essential: Vec<&str> = sc
            .required_tools
            .iter()
            .chain(sc.prerequisite_tools.iter())
            .copied()
            .collect();
        let missing: Vec<&str> = essential
            .iter()
            .copied()
            .filter(|id| !sel.contains(id))
            .collect();
        let leaked: Vec<&str> = sc
            .forbidden_tools
            .iter()
            .copied()
            .filter(|id| sel.contains(id))
            .collect();

        println!(
            "\n[{}] |S|={} tok={} (verbose={}) cov={:.2} conf={:.2} ent={:.2} stop={:?}",
            sc.name,
            ws.metrics.total_selected,
            ws.metrics.total_compact_tokens,
            ws.metrics.total_verbose_tokens,
            ws.metrics.intent_coverage,
            ws.metrics.sibling_confusion,
            ws.metrics.shannon_entropy_nats,
            ws.metrics.stop_reason
        );
        println!("  selected: {:?}", sel);
        if !ws.execution_chains.is_empty() {
            println!("  chains:   {:?}", ws.execution_chains);
        }
        if !missing.is_empty() {
            println!("  MISSING:  {:?}", missing);
        }
        if !leaked.is_empty() {
            println!("  LEAKED:   {:?}", leaked);
        }
    }
}

fn print_live_eval(model: &str, host: &str, mode: &str) {
    let result = match mode {
        "lattice" => run_live_model_eval_regimes(
            model,
            host,
            &[LiveRegime::ToolLatticeNative, LiveRegime::ToolLatticeTscg],
        ),
        _ => run_live_model_eval(model, host),
    };
    match result {
        Ok(reports) => {
            println!("\n=========================================================================================================");
            println!(" REAL-WORLD LIVE MODEL HEAD-TO-HEAD SUMMARY (Model: `{model}`, 500-tool catalog, 8 stateful tasks)");
            println!("=========================================================================================================");
            println!(
                "{:<42} | {:>7} | {:>7} | {:>6} | {:>10} | {:>9} | {:>10} | {:>7}",
                "Regime", "Done%", "Turn1%", "Trap%", "PromptTok", "Wall(ms)", "CanonSaves", "Crashes"
            );
            println!("{}", "-".repeat(115));
            for r in &reports {
                println!(
                    "{:<42} | {:>6.1}% | {:>6.1}% | {:>5.1}% | {:>10.0} | {:>9.0} | {:>10} | {:>7}",
                    r.regime.label(),
                    r.completion_pct,
                    r.first_turn_pct,
                    r.trap_call_pct,
                    r.avg_prompt_tokens,
                    r.avg_wall_ms,
                    r.canon_saves,
                    r.server_parse_crashes
                );
            }
        }
        Err(e) => {
            eprintln!("Live evaluation failed: {e}");
            std::process::exit(1);
        }
    }
}

fn print_protocol_benchmark() {
    match run_live_protocol_benchmark() {
        Ok(rep) => {
            println!("=========================================================================================================");
            println!(" REAL-WORLD LIVE PROTOCOL BENCHMARK (MCP stdio + MCP Streamable HTTP SSE + Proxy-Free UTCP Direct)");
            println!("=========================================================================================================");
            println!(
                "  MCP stdio child process : registered={} | poisoned_quarantined={} | live_rug_pull_quarantined={} | hidden_from_planner={}",
                rep.stdio_registered,
                rep.stdio_poisoned_blocked,
                rep.stdio_rug_pull_blocked,
                rep.rug_pull_hidden_from_planner
            );
            println!(
                "  MCP Streamable HTTP SSE : registered={} | session_id={:?}",
                rep.http_mcp_registered, rep.http_mcp_session_id
            );
            println!(
                "  UTCP Direct HTTP        : registered={} (proxy-free REST execution)",
                rep.utcp_registered
            );
            println!("\n  Live 50-Call Wire Round-Trip Latency (real OS pipes & loopback TCP):");
            println!(
                "  {:<32} | {:>10} | {:>10}",
                "Transport", "P50 (ms)", "P99 (ms)"
            );
            println!("  {}", "-".repeat(58));
            println!(
                "  {:<32} | {:>10.3} | {:>10.3}",
                "1. MCP stdio (OS pipes, JSON-RPC)", rep.mcp_stdio_p50_ms, rep.mcp_stdio_p99_ms
            );
            println!(
                "  {:<32} | {:>10.3} | {:>10.3}",
                "2. MCP Streamable HTTP (SSE)", rep.mcp_http_sse_p50_ms, rep.mcp_http_sse_p99_ms
            );
            println!(
                "  {:<32} | {:>10.3} | {:>10.3}",
                "3. UTCP Direct HTTP (no proxy)", rep.utcp_direct_p50_ms, rep.utcp_direct_p99_ms
            );
            if rep.utcp_direct_p50_ms > 0.0 {
                println!(
                    "\n  Direct UTCP vs. MCP Streamable HTTP SSE P50 ratio: {:.2}x",
                    rep.mcp_http_sse_p50_ms / rep.utcp_direct_p50_ms
                );
            }
        }
        Err(e) => {
            eprintln!("eval-protocols error: {e}");
            std::process::exit(1);
        }
    }
}

fn run_serve_cli(cli_args: &[String]) {
    let mut config_file: Option<String> = None;
    let mut bind = "127.0.0.1:8787".to_string();
    let mut bind_override = false;
    let mut workspace = ".".to_string();
    let mut skills_dir: Option<String> = None;
    let mut audit_log: Option<String> = None;
    let mut catalog_size = 60usize;

    let mut i = 0usize;
    while i < cli_args.len() {
        match cli_args[i].as_str() {
            "--config" if i + 1 < cli_args.len() => {
                config_file = Some(cli_args[i + 1].clone());
                i += 2;
            }
            "--bind" if i + 1 < cli_args.len() => {
                bind = cli_args[i + 1].clone();
                bind_override = true;
                i += 2;
            }
            "--workspace" if i + 1 < cli_args.len() => {
                workspace = cli_args[i + 1].clone();
                i += 2;
            }
            "--skills-dir" if i + 1 < cli_args.len() => {
                skills_dir = Some(cli_args[i + 1].clone());
                i += 2;
            }
            "--audit-log" if i + 1 < cli_args.len() => {
                audit_log = Some(cli_args[i + 1].clone());
                i += 2;
            }
            "--catalog" if i + 1 < cli_args.len() => {
                if let Ok(n) = cli_args[i + 1].parse::<usize>() {
                    catalog_size = n;
                }
                i += 2;
            }
            _ => i += 1,
        }
    }

    if let Some(cfg_path) = config_file {
        let mut cfg = match FederationConfig::from_file(Path::new(&cfg_path)) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("config error: {e}");
                std::process::exit(1);
            }
        };
        if bind_override {
            cfg.bind = bind;
        }
        if let Some(al) = audit_log {
            cfg.audit_log = Some(al);
        }
        let (state, summary) = match bootstrap_router_from_config(&cfg) {
            Ok(res) => res,
            Err(e) => {
                eprintln!("federation bootstrap error: {e}");
                std::process::exit(1);
            }
        };
        println!(
            "Federated bootstrap: backends={:?} | registered={} | poisoned_quarantined={} | skills={}",
            summary.backends_synced,
            summary.registered,
            summary.poisoned,
            summary.skills_approved
        );
        if let Err(e) = serve_forever(&cfg.bind, state) {
            eprintln!("serve error: {e}");
            std::process::exit(1);
        }
        return;
    }

    let mut lattice = ToolLattice::new(&workspace)
        .with_embedder(Box::new(SemanticConceptEmbedder));
    if catalog_size > 0 {
        for t in build_realistic_catalog(catalog_size) {
            let _ = lattice.register_tool(t);
        }
    }

    let mut skills = SkillCatalog::new();
    if let Some(dir) = &skills_dir {
        let rep = skills.load_directory(Path::new(dir), lattice.known_namespaces());
        let _ = skills.sync_into_lattice(&mut lattice);
        if !rep.quarantined_poisoned.is_empty() {
            eprintln!(
                "Warning: quarantined {} poisoned SKILL.md files from '{}'",
                rep.quarantined_poisoned.len(),
                dir
            );
        }
    }
    lattice.rebuild_index();

    let mut state = RouterState::new(lattice, skills, WorldState::new());
    if let Some(al) = audit_log {
        state = state.with_audit(AuditLog::new().with_file_sink(al));
    }
    if let Err(e) = serve_forever(&bind, state) {
        eprintln!("serve error: {e}");
        std::process::exit(1);
    }
}

fn print_demo() {
    let catalog = build_realistic_catalog(500);
    let mut lattice = ToolLattice::new("/workspace");
    for t in catalog {
        let _ = lattice.register_tool(t);
    }
    lattice.start_session("You are a precision agent.", &["fs.read_file"]);

    let world = WorldState::new().with_predicates(&["env:git_repo", "env:network"]);
    if let Ok(plan) = lattice.plan_turn(
        "Open a GitHub pull request with my local bugfix changes",
        &world,
        ContextBudget::slm_4k(),
        None,
    ) {
        println!("=== LIVE SLM-4K DEMO: Multi-Hop Prerequisite Chain out of 500 Tools ===");
        println!(
            "Selected {} tools ({} compact tokens vs {} verbose JSON tokens; {} tools blocked by logic)",
            plan.working_set.metrics.total_selected,
            plan.working_set.metrics.total_compact_tokens,
            plan.working_set.metrics.total_verbose_tokens,
            plan.working_set.metrics.blocked_by_logic
        );
        println!("\n{}", plan.rendered_tools_compact);
    }
}
