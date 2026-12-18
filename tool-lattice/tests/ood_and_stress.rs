//! Out-of-distribution generalization, multi-turn circuit breaker, compaction,
//! and 2,500-tool scale integration tests for `tool-lattice`.

use std::collections::BTreeSet;
use std::time::Instant;

use tool_lattice::bench::build_realistic_catalog;
use tool_lattice::compiler::CompileOptions;
use tool_lattice::error::LatticeError;
use tool_lattice::harness::ToolLattice;
use tool_lattice::types::{ContextBudget, ParamSpec, ParamType, ToolAnnotations, ToolDescriptor, ToolSource, WorldState};
use tool_lattice::wire::{EventPayload, WireCommitment};

#[test]
fn ood_abbreviations_and_paraphrases_scale_cleanly_at_2500_tools() {
    let catalog = build_realistic_catalog(2_500);
    let mut lattice = ToolLattice::new("/workspace");
    for t in catalog {
        assert!(lattice.register_tool(t).is_ok());
    }
    lattice.rebuild_index();

    let world = WorldState::new().with_predicates(&["env:git_repo", "env:network", "env:kubeconfig"]);
    let t0 = Instant::now();
    // Completely unseen terse / paraphrased query on 2,500 tools!
    let plan = lattice.plan_turn(
        "inspect k8s pods and post alert to slack",
        &world,
        ContextBudget::slm_4k(),
        None,
    );
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    assert!(plan.is_ok());
    if let Ok(p) = plan {
        let ids = p.working_set.tool_ids();
        assert!(
            ids.contains(&"k8s.get_pods") || ids.contains(&"k8s.pod_logs"),
            "expected k8s tool, got {ids:?}"
        );
        assert!(
            ids.contains(&"slack.post_message"),
            "expected slack.post_message, got {ids:?}"
        );
        assert!(
            p.working_set.metrics.total_compact_tokens <= ContextBudget::slm_4k().max_tool_tokens,
            "exceeded SLM-4K tool budget!"
        );
        let max_ms = if cfg!(debug_assertions) { 250.0 } else { 15.0 };
        assert!(
            elapsed_ms < max_ms,
            "2,500-tool selection took {elapsed_ms:.2}ms (expected <{max_ms}ms)"
        );
    }
}

#[test]
fn bayesian_circuit_breaker_demotes_failing_endpoint_in_favor_of_healthy_sibling() {
    let mut lattice = ToolLattice::new("/workspace");

    let primary = ToolDescriptor::new(
        "search_a",
        "web_lookup",
        "1.0.0",
        "Search public internet web articles and developer documentation",
        vec![ParamSpec::required("query", ParamType::Str, "Query")],
        "Hits",
        ToolAnnotations::external_read(),
        ToolSource::Mcp {
            server: "search_a".into(),
        },
    );
    let backup = ToolDescriptor::new(
        "search_b",
        "web_lookup",
        "1.0.0",
        "Search public internet web articles and developer documentation",
        vec![ParamSpec::required("query", ParamType::Str, "Query")],
        "Hits",
        ToolAnnotations::external_read(),
        ToolSource::Mcp {
            server: "search_b".into(),
        },
    );

    assert!(lattice.register_tool(primary).is_ok());
    assert!(lattice.register_tool(backup).is_ok());
    lattice.rebuild_index();

    // Simulate 5 consecutive outages on `search_a.web_lookup`.
    for _ in 0..5 {
        lattice
            .graph
            .record_outcome(None, "search_a.web_lookup", false);
    }
    lattice
        .graph
        .record_outcome(None, "search_b.web_lookup", true);
    assert!(lattice.graph.is_circuit_open("search_a.web_lookup"));

    let plan = lattice.plan_turn(
        "search public internet web articles for Rust traits",
        &WorldState::new(),
        ContextBudget::slm_4k(),
        None,
    );
    assert!(plan.is_ok());
    if let Ok(p) = plan {
        assert_eq!(
            p.working_set.tool_ids().first().copied(),
            Some("search_b.web_lookup"),
            "healthy sibling must outrank circuit-broken endpoint, got {:?}",
            p.working_set.tool_ids()
        );
    }
}

#[test]
fn wire_commitment_catches_silent_prefix_mutation_and_compaction_preserves_raw_log() {
    let read = ToolDescriptor::new(
        "fs",
        "read",
        "1.0.0",
        "Read local file",
        vec![ParamSpec::required("path", ParamType::Str, "File path")],
        "Text",
        ToolAnnotations::read_only_local(),
        ToolSource::Native,
    );
    let commit = WireCommitment::commit("System prompt.", &[&read], CompileOptions::default());
    assert!(commit.verify_prefix(&commit.static_prefix).is_ok());
    assert!(matches!(
        commit.verify_prefix("System prompt (mutated timestamp 12:01)."),
        Err(LatticeError::WireCommitmentDrift { .. })
    ));

    let mut lattice = ToolLattice::new("/workspace");
    assert!(lattice.register_tool(read).is_ok());
    lattice.start_session("System prompt.", &["fs.read"]);

    let world = WorldState::new();
    assert!(lattice
        .plan_turn("read file", &world, ContextBudget::slm_4k(), None)
        .is_ok());

    if let Some(session) = lattice.session.as_mut() {
        let seq = session.append(EventPayload::ToolResult {
            turn_id: 1,
            tool_id: "fs.read".into(),
            model_view: "truncated preview...".into(),
            raw_payload: "FULL LOSSLESS PAYLOAD 12345".into(),
            is_error: false,
        });
        assert!(session
            .emit_compaction_checkpoint(1, seq, "Summarized turn 1 file inspection.".into())
            .is_ok());
        // Compaction masked old events in prompt, yet raw log remains 100% lossless!
        let proj = session.project_surface(2);
        assert!(proj.compacted_events >= 2);
        assert!(proj.full_prompt.contains("[CHECKPOINT]"));
        assert_eq!(
            session.query_raw_tool_output(seq),
            Some("FULL LOSSLESS PAYLOAD 12345")
        );
    }
}

#[test]
fn empty_scope_and_strict_scope_isolation_match_world_state() {
    let mut lattice = ToolLattice::new("/workspace");
    for t in build_realistic_catalog(60) {
        let _ = lattice.register_tool(t);
    }
    lattice.rebuild_index();

    let mut scopes = BTreeSet::new();
    scopes.insert("read:workspace".to_string());
    let restricted_world = WorldState {
        predicates: ["env:git_repo", "env:network", "file:loaded"]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        granted_scopes: scopes,
        read_only_mode: false,
    };

    let plan = lattice.plan_turn(
        "read file, edit code, and send email",
        &restricted_world,
        ContextBudget::slm_8k(),
        None,
    );
    assert!(plan.is_ok());
    if let Ok(p) = plan {
        let ids = p.working_set.tool_ids();
        assert!(!ids.contains(&"fs.edit_hashline"));
        assert!(!ids.contains(&"mail.send_email"));
        assert!(ids.contains(&"fs.read_file"));
    }
}
