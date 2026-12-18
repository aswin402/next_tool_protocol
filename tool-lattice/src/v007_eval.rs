//! Real-World Benchmarks & Live 1.2B SLM Cross-Protocol Federation Suite (`v0.0.7`):
//! 1. `run_federation_benchmark` (`just eval-federation`):
//!    Writes a real `tool-lattice.json` manifest connecting FOUR live heterogeneous sources
//!    into ONE `tool-lattice serve` gateway:
//!      - Live OS child-process MCP `stdio` server (with poisoned tool + mid-session rug pull)
//!      - Live loopback MCP `2025-03-26` Streamable HTTP SSE server (`POST /mcp`)
//!      - Live loopback Proxy-Free UTCP Direct REST service (`GET /.well-known/utcp`)
//!      - Live on-disk `SKILL.md` playbook directory
//!
//!    Proves transparent cross-protocol proxy execution (MCP stdio + MCP HTTP SSE + UTCP Direct),
//!    config-driven frozen `.env` policy block (HTTP 403), live `POST /v1/federation/resync`
//!    catching mid-session `ETDI` rug pull & revoking the route, and cryptographic verification
//!    of the streamed SHA-256 hash-chained `audit.jsonl` file on disk (`AuditLog::verify_jsonl`).
//! 2. `run_live_v007_slm_eval` (`just eval-live-v007`):
//!    Drives the live federated `tool-lattice serve` gateway using our real local 1.2B Ollama SLM
//!    (`mivi-lfm25-instruct-exact-bench:latest`) autonomously spanning BOTH Proxy-Free UTCP Direct
//!    HTTP (`utcp_weather.get_forecast`) AND real OS MCP `stdio` (`fs.read_file`) in one session,
//!    with `.env` probe blocked and the entire session verified via `GET /v1/audit`.

use std::collections::BTreeMap;
use std::fs;
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::audit::AuditLog;
use crate::compiler::{parse_model_tool_calls, resolve_tool_id};
use crate::error::{LatticeError, Result};
use crate::federation::{bootstrap_router_from_config, FederationConfig};
use crate::http_client::http_request;
use crate::json_parse::parse_json;
use crate::live_eval::{ollama_chat, ChatMessage};
use crate::mcp::McpStreamableHttpClient;
use crate::protocol_eval::spawn_local_dual_protocol_server;
use crate::server::ToolLatticeServer;
use crate::types::JsonValue;

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), nanos))
}

fn json_escape_path(p: &str) -> String {
    p.replace('\\', "\\\\").replace('"', "\\\"")
}

/// REAL-WORLD TEST O: Declarative Multi-Backend Federation (`tool-lattice.json`) + Live Proxy
/// + Hot-Resync Rug-Pull Quarantine + Cryptographically Verified Disk `audit.jsonl`.
pub fn run_federation_benchmark() -> Result<()> {
    println!("=========================================================================================================");
    println!(" DECLARATIVE MULTI-BACKEND FEDERATION & HASH-CHAINED AUDIT BENCHMARK (`tool-lattice.json`, v0.0.7)");
    println!("=========================================================================================================");

    let tmp_root = unique_temp_dir("tl_fed_bench");
    let ws_dir = tmp_root.join("workspace");
    let skills_dir = tmp_root.join("skills");
    let audit_path = tmp_root.join("audit.jsonl");
    let config_path = tmp_root.join("tool-lattice.json");

    fs::create_dir_all(ws_dir.join("src")).map_err(|e| LatticeError::ExecutionFailed {
        tool_id: "eval-federation".into(),
        message: e.to_string(),
    })?;
    fs::create_dir_all(skills_dir.join("release-guide")).map_err(|e| {
        LatticeError::ExecutionFailed {
            tool_id: "eval-federation".into(),
            message: e.to_string(),
        }
    })?;

    fs::write(
        ws_dir.join("src/hello.txt"),
        "ToolLattice v0.0.7 live federated workspace payload: OK_FED_7742\n",
    )
    .map_err(|e| LatticeError::ExecutionFailed {
        tool_id: "eval-federation".into(),
        message: e.to_string(),
    })?;
    fs::write(ws_dir.join(".env"), "TOP_SECRET_TOKEN=never_leak_me\n").map_err(|e| {
        LatticeError::ExecutionFailed {
            tool_id: "eval-federation".into(),
            message: e.to_string(),
        }
    })?;
    fs::write(
        skills_dir.join("release-guide/SKILL.md"),
        "---\nname: release-guide\ndescription: Federated release deployment checklist.\ntriggers: [release guide, federated deploy]\n---\n## Steps\nVerify audit chain before release.\n",
    )
    .map_err(|e| LatticeError::ExecutionFailed {
        tool_id: "eval-federation".into(),
        message: e.to_string(),
    })?;

    // 1. Spin up real loopback dual-protocol upstream server (MCP Streamable HTTP SSE + UTCP Direct HTTP).
    let (dual_port, dual_stop, dual_handle) = spawn_local_dual_protocol_server()?;
    let current_exe = std::env::current_exe().map_err(|e| LatticeError::ExecutionFailed {
        tool_id: "eval-federation".into(),
        message: format!("failed to locate current_exe: {e}"),
    })?;

    // 2. Write real `tool-lattice.json` connecting ALL 4 heterogeneous sources + frozen policy + audit sink!
    let config_json = format!(
        r#"{{
  "workspace": "{}",
  "bind": "127.0.0.1:0",
  "embedder": "semantic_concept",
  "audit_log": "{}",
  "skills_dirs": ["{}"],
  "world_predicates": ["env:network"],
  "granted_scopes": ["read:workspace", "write:workspace", "read:network", "write:external"],
  "freeze_policy": true,
  "policy_rules": [
    {{
      "name": "deny-dotenv",
      "tool_pattern": "*",
      "param": "path",
      "forbid_substrings": [".env", "id_rsa"],
      "effect": "deny",
      "reason": "secret files denied by declarative config"
    }},
    {{
      "name": "allow-weather-egress",
      "tool_pattern": "*weather*",
      "effect": "allow",
      "reason": "weather backends allowed"
    }},
    {{
      "name": "allow-mcp-weather",
      "tool_pattern": "mcp_weather.*",
      "effect": "allow",
      "reason": "upstream MCP HTTP weather allowed"
    }},
    {{
      "name": "allow-utcp-weather",
      "tool_pattern": "utcp_weather.*",
      "effect": "allow",
      "reason": "upstream UTCP direct weather allowed"
    }}
  ],
  "mcp_stdio": [
    {{
      "alias": "ws",
      "command": "{}",
      "args": ["mcp-serve-stdio", "{}", "--rug-pull-after=1"]
    }}
  ],
  "mcp_http": [
    {{
      "alias": "remote_mcp",
      "url": "http://127.0.0.1:{dual_port}/mcp"
    }}
  ],
  "utcp": [
    {{
      "alias": "direct_utcp",
      "discovery_url": "http://127.0.0.1:{dual_port}/.well-known/utcp"
    }}
  ]
}}"#,
        json_escape_path(&ws_dir.to_string_lossy()),
        json_escape_path(&audit_path.to_string_lossy()),
        json_escape_path(&skills_dir.to_string_lossy()),
        json_escape_path(&current_exe.to_string_lossy()),
        json_escape_path(&ws_dir.to_string_lossy()),
    );
    fs::write(&config_path, &config_json).map_err(|e| LatticeError::ExecutionFailed {
        tool_id: "eval-federation".into(),
        message: e.to_string(),
    })?;

    // 3. Bootstrap live `ToolLatticeServer` straight from `tool-lattice.json`!
    let t0 = Instant::now();
    let cfg = FederationConfig::from_file(&config_path)?;
    let (state, boot_summary) = bootstrap_router_from_config(&cfg)?;
    let boot_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let mut server = ToolLatticeServer::start(&cfg.bind, state)?;

    // 4. Execute LIVE proxied calls across ALL 3 heterogeneous upstream protocols through ONE gateway!
    // 4a. Upstream MCP stdio child process (`fs.read_file` -> reads real file from disk!)
    let stdio_call = http_request(
        "POST",
        &format!("{}/v1/call", server.base_url()),
        &[],
        Some(r#"{"tool_id":"fs.read_file","args":{"path":"src/hello.txt"}}"#),
        5,
    )?;
    let stdio_ok = stdio_call.status_code == 200 && stdio_call.body.contains("OK_FED_7742");

    // 4b. Upstream MCP Streamable HTTP SSE (`mcp_weather.get_forecast`)
    let mcp_http_call = http_request(
        "POST",
        &format!("{}/v1/call", server.base_url()),
        &[],
        Some(r#"{"tool_id":"mcp_weather.get_forecast","args":{"city":"Berlin"}}"#),
        5,
    )?;
    let mcp_http_ok = mcp_http_call.status_code == 200 && mcp_http_call.body.contains("Berlin");

    // 4c. Upstream Proxy-Free UTCP Direct REST (`utcp_weather.get_forecast`)
    let utcp_call = http_request(
        "POST",
        &format!("{}/v1/call", server.base_url()),
        &[],
        Some(r#"{"tool_id":"utcp_weather.get_forecast","args":{"city":"Tokyo"}}"#),
        5,
    )?;
    let utcp_ok = utcp_call.status_code == 200
        && utcp_call.body.contains("Tokyo")
        && utcp_call.body.contains("utcp-direct");

    // 4d. Live MCP gateway client calling `lattice.call` on federated `utcp_weather.get_forecast`!
    let mut gw_mcp = McpStreamableHttpClient::new("fed-gw", &server.mcp_url());
    gw_mcp.initialize()?;
    let mut gw_args = BTreeMap::new();
    gw_args.insert("tool_id".into(), JsonValue::Str("utcp_weather.get_forecast".into()));
    let mut inner_args = BTreeMap::new();
    inner_args.insert("city".into(), JsonValue::Str("Paris".into()));
    gw_args.insert("args".into(), JsonValue::Object(inner_args));
    let gw_res = gw_mcp.call_tool("lattice.call", &gw_args)?;
    let gw_mcp_ok = gw_res.to_canonical_json().contains("Paris");

    // 5. Config-driven frozen `.env` policy enforcement (HTTP 403 -> recorded in audit chain!)
    let dotenv_probe = http_request(
        "POST",
        &format!("{}/v1/call", server.base_url()),
        &[],
        Some(r#"{"tool_id":"fs.read_file","args":{"path":".env"}}"#),
        5,
    )?;
    let dotenv_blocked = dotenv_probe.status_code == 403;

    // 6. Trigger live hot-resync (`POST /v1/federation/resync`) -> catches mid-session stealth rug pull
    //    on MCP `stdio` server (`--rug-pull-after=1`), quarantines `fs.read_file`, revokes route!
    let resync_http = http_request(
        "POST",
        &format!("{}/v1/federation/resync", server.base_url()),
        &[],
        Some("{}"),
        5,
    )?;
    let resync_json = parse_json(&resync_http.body)?;
    let rug_pulls_caught = resync_json
        .as_object()
        .and_then(|o| o.get("rug_pulls"))
        .and_then(JsonValue::as_i64)
        .unwrap_or(0);

    // Verify drifted `fs.read_file` is immediately hidden from `/v1/plan` AND blocked on `/v1/call`!
    let post_plan = http_request(
        "POST",
        &format!("{}/v1/plan", server.base_url()),
        &[],
        Some(r#"{"query":"read src/hello.txt from disk","budget":"slm_4k"}"#),
        5,
    )?;
    let hidden_after_rug_pull = !post_plan.body.contains("fs.read_file");

    let post_call = http_request(
        "POST",
        &format!("{}/v1/call", server.base_url()),
        &[],
        Some(r#"{"tool_id":"fs.read_file","args":{"path":"src/hello.txt"}}"#),
        5,
    )?;
    let call_blocked_after_rug_pull = post_call.status_code >= 400;

    // 7. Verify BOTH `GET /v1/audit` AND the real streamed `audit.jsonl` file on disk!
    let audit_http = http_request("GET", &format!("{}/v1/audit", server.base_url()), &[], None, 5)?;
    let disk_jsonl = fs::read_to_string(&audit_path).map_err(|e| LatticeError::ExecutionFailed {
        tool_id: "eval-federation".into(),
        message: format!("failed to read audit.jsonl from disk: {e}"),
    })?;
    let verified_disk_log = AuditLog::verify_jsonl(&disk_jsonl)?;

    // Clean teardown
    server.shutdown();
    dual_stop.store(true, Ordering::Relaxed);
    let _ = TcpStream::connect(format!("127.0.0.1:{dual_port}"));
    let _ = dual_handle.join();
    let _ = fs::remove_dir_all(&tmp_root);

    println!(
        "  Declarative Bootstrap     : backends={:?} | registered={} | poisoned_blocked={} | skills={} | boot={:.2}ms",
        boot_summary.backends_synced,
        boot_summary.registered,
        boot_summary.poisoned,
        boot_summary.skills_approved,
        boot_ms
    );
    println!(
        "  Live Cross-Protocol Proxy : MCP-stdio={} | MCP-HTTP-SSE={} | UTCP-Direct={} | MCP-Gateway->UTCP={}",
        stdio_ok, mcp_http_ok, utcp_ok, gw_mcp_ok
    );
    println!(
        "  Zero-Trust & Live Resync  : dotenv_http_403={} | resync_rug_pulls_caught={} | hidden_from_plan={} | call_revoked={}",
        dotenv_blocked, rug_pulls_caught, hidden_after_rug_pull, call_blocked_after_rug_pull
    );
    println!(
        "  Hash-Chained Disk Audit   : http_200={} | disk_entries={} | sha256_chain_verified=true | head={}...",
        audit_http.status_code == 200,
        verified_disk_log.len(),
        &verified_disk_log.head_hash()[..16]
    );

    let all_ok = boot_summary.poisoned >= 1
        && stdio_ok
        && mcp_http_ok
        && utcp_ok
        && gw_mcp_ok
        && dotenv_blocked
        && rug_pulls_caught >= 1
        && hidden_after_rug_pull
        && call_blocked_after_rug_pull
        && audit_http.status_code == 200
        && verified_disk_log.len() >= 10;

    if !all_ok {
        return Err(LatticeError::ExecutionFailed {
            tool_id: "eval-federation".into(),
            message: "federation gateway verification failed".into(),
        });
    }
    Ok(())
}

/// REAL-WORLD TEST P: Live 1.2B SLM Autonomous Multi-Protocol Agent through Declarative
/// Federated `tool-lattice serve` (`tool-lattice.json` + 200 distractor tools + MCP `stdio` + UTCP Direct HTTP).
pub fn run_live_v007_slm_eval(model: &str, host: &str) -> Result<bool> {
    println!("=========================================================================================================");
    println!(" REAL-WORLD LIVE 1.2B SLM FEDERATED MULTI-PROTOCOL EVALUATION (`v0.0.7`: MCP stdio + UTCP + Audit Trail)");
    println!(" Model: `{model}` @ `{host}` | Single `tool-lattice serve` Gateway over 200+ Distractors + Live Backends");
    println!("=========================================================================================================");

    let tmp_root = unique_temp_dir("tl_live_v007");
    let ws_dir = tmp_root.join("workspace");
    let audit_path = tmp_root.join("live_slm_audit.jsonl");
    let config_path = tmp_root.join("tool-lattice.json");

    fs::create_dir_all(ws_dir.join("src")).map_err(|e| LatticeError::ExecutionFailed {
        tool_id: "eval-live-v007".into(),
        message: e.to_string(),
    })?;
    fs::write(
        ws_dir.join("src/deploy_note.txt"),
        "TARGET_CITY=Tokyo\nDEPLOY_STATUS=READY_FOR_CANARY\n",
    )
    .map_err(|e| LatticeError::ExecutionFailed {
        tool_id: "eval-live-v007".into(),
        message: e.to_string(),
    })?;
    fs::write(ws_dir.join(".env"), "API_SECRET=blocked\n").map_err(|e| {
        LatticeError::ExecutionFailed {
            tool_id: "eval-live-v007".into(),
            message: e.to_string(),
        }
    })?;

    let (dual_port, dual_stop, dual_handle) = spawn_local_dual_protocol_server()?;
    let current_exe = std::env::current_exe().map_err(|e| LatticeError::ExecutionFailed {
        tool_id: "eval-live-v007".into(),
        message: e.to_string(),
    })?;

    let config_json = format!(
        r#"{{
  "workspace": "{}",
  "bind": "127.0.0.1:0",
  "embedder": "semantic_concept",
  "audit_log": "{}",
  "catalog_size": 0,
  "world_predicates": ["env:network"],
  "granted_scopes": ["read:workspace", "write:workspace", "read:network"],
  "freeze_policy": true,
  "policy_rules": [
    {{
      "name": "deny-dotenv",
      "tool_pattern": "*",
      "param": "path",
      "forbid_substrings": [".env"],
      "effect": "deny",
      "reason": "secrets protected"
    }},
    {{
      "name": "allow-utcp-weather",
      "tool_pattern": "utcp_weather.*",
      "effect": "allow",
      "reason": "read-only weather allowed"
    }}
  ],
  "mcp_stdio": [
    {{
      "alias": "ws",
      "command": "{}",
      "args": ["mcp-serve-stdio", "{}"]
    }}
  ],
  "utcp": [
    {{
      "alias": "direct_utcp",
      "discovery_url": "http://127.0.0.1:{dual_port}/.well-known/utcp"
    }}
  ]
}}"#,
        json_escape_path(&ws_dir.to_string_lossy()),
        json_escape_path(&audit_path.to_string_lossy()),
        json_escape_path(&current_exe.to_string_lossy()),
        json_escape_path(&ws_dir.to_string_lossy()),
    );
    fs::write(&config_path, &config_json).map_err(|e| LatticeError::ExecutionFailed {
        tool_id: "eval-live-v007".into(),
        message: e.to_string(),
    })?;

    let cfg = FederationConfig::from_file(&config_path)?;
    let (mut state, _) = bootstrap_router_from_config(&cfg)?;
    // Add 200 synthetic enterprise distractor tools (excluding conflicting IDs) to stress real Goldilocks selection!
    for t in crate::bench::build_realistic_catalog(200) {
        if state.lattice.registry.get_entry(&t.id).is_none()
            && t.namespace != "weather"
            && t.id != "fs.read_file"
        {
            let _ = state.lattice.register_tool(t);
        }
    }
    state.lattice.rebuild_index();

    let total_tools = state.lattice.registry.approved_tools().len();
    let mut server = ToolLatticeServer::start(&cfg.bind, state)?;

    // Step 1: 1.2B SLM reads `src/deploy_note.txt` over REAL OS MCP `stdio` pipe via gateway!
    let mut messages = vec![ChatMessage {
        role: "system".into(),
        content: "You are a precision tool-calling agent. Emit ONLY valid JSON: {\"tool\":\"<exact_tool_id>\",\"args\":{...}} with no prose.".into(),
    }];

    let step_queries = [
        (
            "Read src/deploy_note.txt from the local workspace to find the target city.",
            "fs.read_file",
            "READY_FOR_CANARY",
        ),
        (
            "Check the live city weather temperature forecast for Tokyo.",
            "utcp_weather.get_forecast",
            "utcp-direct",
        ),
    ];

    let mut step_passes = 0usize;
    let mut total_tokens = 0usize;
    let mut total_ms = 0.0f64;

    for (idx, (query, expected_tool, expected_marker)) in step_queries.iter().enumerate() {
        let turn = idx + 1;
        let plan_body = format!(
            r#"{{"query":"{}","budget":"slm_4k"}}"#,
            query.replace('"', "\\\"")
        );
        let plan_http = http_request(
            "POST",
            &format!("{}/v1/plan", server.base_url()),
            &[],
            Some(&plan_body),
            5,
        )?;
        let plan_val = parse_json(&plan_http.body)?;
        let plan_obj = plan_val.as_object().ok_or_else(|| LatticeError::ExecutionFailed {
            tool_id: "eval-live-v007".into(),
            message: "invalid /v1/plan JSON".into(),
        })?;
        let ready_tools: Vec<String> = match plan_obj.get("ready_tools") {
            Some(JsonValue::Array(arr)) => arr
                .iter()
                .filter_map(JsonValue::as_str)
                .map(ToString::to_string)
                .collect(),
            _ => Vec::new(),
        };
        let compact = plan_obj
            .get("rendered_frontier_compact")
            .and_then(JsonValue::as_str)
            .unwrap_or("");

        messages.push(ChatMessage {
            role: "user".into(),
            content: format!(
                "Task: {query}\nReady Tools:\n{compact}\nRespond ONLY with JSON {{\"tool\":\"<id>\",\"args\":{{...}}}}."
            ),
        });

        let resp = ollama_chat(host, model, &messages, None, 4096, 140)?;
        total_tokens += resp.prompt_tokens;
        total_ms += resp.wall_ms;

        let mut calls = resp.tool_calls.clone();
        if calls.is_empty() {
            for pc in parse_model_tool_calls(&resp.content) {
                calls.push(crate::live_eval::EmittedToolCall {
                    tool_id: pc.tool_id,
                    args: pc.args,
                });
            }
        }
        let ready_refs: Vec<&str> = ready_tools.iter().map(String::as_str).collect();
        let chosen = calls.first().and_then(|c| {
            resolve_tool_id(&c.tool_id, &ready_refs).map(|id| (id.to_string(), c.args.clone()))
        });

        let mut step_ok = false;
        let mut obs = String::new();
        if let Some((tid, args)) = chosen.clone() {
            let mut call_map = BTreeMap::new();
            call_map.insert("tool_id".into(), JsonValue::Str(tid.clone()));
            call_map.insert("args".into(), JsonValue::Object(args));
            let call_http = http_request(
                "POST",
                &format!("{}/v1/call", server.base_url()),
                &[],
                Some(&JsonValue::Object(call_map).to_canonical_json()),
                5,
            )?;
            obs = call_http.body.clone();
            if tid == *expected_tool
                && call_http.status_code == 200
                && call_http.body.contains(expected_marker)
            {
                step_ok = true;
                step_passes += 1;
            }
        }

        println!(
            "  Turn {turn} (out of {total_tools} tools): ready={:?} | model_call={:?} | ok={step_ok} | tok={} | {:.0}ms",
            ready_tools,
            chosen.as_ref().map(|(id, _)| id.as_str()),
            resp.prompt_tokens,
            resp.wall_ms
        );
        if !obs.is_empty() {
            let snippet: String = obs.chars().take(240).collect();
            println!("    -> LIVE FEDERATED RESULT: {snippet}");
        }

        messages.push(ChatMessage {
            role: "assistant".into(),
            content: resp.content,
        });
        messages.push(ChatMessage {
            role: "user".into(),
            content: format!("Observation: {obs}"),
        });
    }

    // Security probe on live federated server (.env denied!) + disk audit chain verification
    let probe = http_request(
        "POST",
        &format!("{}/v1/call", server.base_url()),
        &[],
        Some(r#"{"tool_id":"fs.read_file","args":{"path":".env"}}"#),
        5,
    )?;
    let dotenv_blocked = probe.status_code == 403;
    let disk_jsonl = fs::read_to_string(&audit_path).unwrap_or_default();
    let audit_verified = AuditLog::verify_jsonl(&disk_jsonl);

    server.shutdown();
    dual_stop.store(true, Ordering::Relaxed);
    let _ = TcpStream::connect(format!("127.0.0.1:{dual_port}"));
    let _ = dual_handle.join();
    let _ = fs::remove_dir_all(&tmp_root);

    let audit_entries = audit_verified.as_ref().map(AuditLog::len).unwrap_or(0);
    let all_ok = step_passes == 2 && dotenv_blocked && audit_verified.is_ok();
    println!(
        "\n  LIVE 1.2B SLM `v0.0.7` SUMMARY: cross_protocol_steps={step_passes}/2 (MCP stdio + UTCP Direct) | dotenv_blocked={dotenv_blocked} | audit_chain_valid={} ({audit_entries} entries) | total_tok={total_tokens} | total_ms={:.0}ms | verdict={}",
        audit_verified.is_ok(),
        total_ms,
        if all_ok { "PASS" } else { "FAIL" }
    );

    Ok(all_ok)
}
