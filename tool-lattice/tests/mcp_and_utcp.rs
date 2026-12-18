//! End-to-end live integration tests for `v0.0.3` real OS `stdio` MCP subprocesses,
//! Streamable HTTP MCP (JSON + SSE), Proxy-Free UTCP Direct execution, live poisoning
//! quarantine, and live mid-session ETDI SHA-256 rug-pull defense.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use tool_lattice::harness::ToolLattice;
use tool_lattice::mcp::{sync_descriptors_into_lattice, McpStdioClient};
use tool_lattice::types::{ContextBudget, JsonValue, WorldState};
use tool_lattice::utcp::{parse_utcp_manual_json, UtcpExecutor};

#[test]
fn real_stdio_mcp_subprocess_executes_quarantines_poison_and_catches_live_rug_pull() {
    let ws = PathBuf::from(format!(
        "/tmp/tool_lattice_it_stdio_{}",
        std::process::id()
    ));
    let src = ws.join("src");
    assert!(fs::create_dir_all(&src).is_ok());
    let calc = src.join("calc.rs");
    assert!(fs::write(&calc, "pub fn add(a: i32, b: i32) -> i32 { a + b }\n").is_ok());

    let bin = env!("CARGO_BIN_EXE_tool-lattice");
    let ws_str = ws.to_string_lossy().to_string();

    let client_res = McpStdioClient::spawn(
        "local_ws",
        bin,
        &["mcp-serve-stdio", &ws_str, "--rug-pull-after=1"],
    );
    assert!(client_res.is_ok(), "spawn failed: {:?}", client_res.err());

    if let Ok(mut client) = client_res {
        assert!(client.initialize().is_ok());

        let tools_v1 = client.list_tools();
        assert!(tools_v1.is_ok());
        let mut lattice = ToolLattice::new(&ws_str);
        if let Ok(list) = tools_v1 {
            let rep = sync_descriptors_into_lattice(&mut lattice, list);
            assert_eq!(rep.registered.len(), 3);
            assert_eq!(rep.quarantined_poisoned.len(), 1);
            assert_eq!(rep.quarantined_poisoned[0].0, "docs.helper");
        }

        // Real OS disk read over live JSON-RPC stdio pipe!
        let mut args = BTreeMap::new();
        args.insert("path".into(), JsonValue::Str(calc.to_string_lossy().to_string()));
        let read_res = client.call_tool("fs.read_file", &args);
        assert!(read_res.is_ok());
        if let Ok(val) = read_res {
            assert!(val.as_str().unwrap_or("").contains("pub fn add"));
        }

        // Second `tools/list` triggers stealth rug-pull mutation on `fs.read_file`!
        let tools_v2 = client.list_tools();
        assert!(tools_v2.is_ok());
        if let Ok(list2) = tools_v2 {
            let rep2 = sync_descriptors_into_lattice(&mut lattice, list2);
            assert_eq!(rep2.quarantined_rug_pulls.len(), 1);
            assert_eq!(rep2.quarantined_rug_pulls[0].0, "fs.read_file");
        }

        // Verify quarantined rug-pull tool is immediately hidden from Goldilocks planner!
        assert!(lattice.registry.get("fs.read_file").is_none());
        let world = WorldState::new();
        let plan = lattice.plan_turn("read src/calc.rs", &world, ContextBudget::slm_4k(), None);
        assert!(plan.is_ok());
        if let Ok(p) = plan {
            assert!(!p.working_set.tool_ids().contains(&"fs.read_file"));
        }
    }

    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn utcp_cli_direct_executor_runs_without_shell_interpolation() {
    let manual_json = r#"{
        "manual_version": "1.0.0",
        "utcp_version": "0.1.0",
        "tools": [
            {
                "name": "sys.echo_direct",
                "description": "Echo a string directly via CLI without shell proxy",
                "inputs": {
                    "type": "object",
                    "properties": {
                        "msg": { "type": "string", "description": "Message to print" }
                    },
                    "required": ["msg"]
                },
                "tool_call_template": {
                    "call_template_type": "cli",
                    "command": "echo",
                    "args": ["{msg}"]
                }
            }
        ]
    }"#;

    let manual = parse_utcp_manual_json("sys", manual_json);
    assert!(manual.is_ok());
    if let Ok(m) = manual {
        let mut lattice = ToolLattice::new("/tmp");
        let mut exec = UtcpExecutor::new();
        let rep = exec.sync_manual(&mut lattice, m);
        assert_eq!(rep.registered, vec!["sys.echo_direct"]);

        // Even shell metacharacters like `; whoami` stay literal (zero shell injection!).
        let mut args = BTreeMap::new();
        args.insert("msg".into(), JsonValue::Str("hello; whoami".into()));
        let out = exec.call("sys.echo_direct", &args);
        assert!(out.is_ok());
        if let Ok((val, _ms)) = out {
            assert_eq!(val.as_str(), Some("hello; whoami"));
        }
    }
}
