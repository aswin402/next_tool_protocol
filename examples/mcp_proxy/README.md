# One-Command MCP Proxy Sidecar (`Next Tool Protocol`)

Run `tool-lattice serve` in front of your MCP servers (`stdio` or Streamable HTTP) and `UTCP` backends with `Lattice-Decide-10M v8` (`6.35 MB`, `~8 ms` P50) attached.

## 1. Start the Sidecar

```bash
tool-lattice/target/release/tool-lattice serve \
  --config examples/mcp_proxy/tool-lattice.example.json \
  --bind 127.0.0.1:8787 \
  --catalog 500 \
  --neural-v4 model/checkpoints/lattice_decide_10m_v8_q8q4.tld
```

## 2. Connect Claude Code / Cursor / Any MCP Client

Point your MCP client at Streamable HTTP `http://127.0.0.1:8787/mcp` (exposes `lattice.plan`, `lattice.execute`, `lattice.feedback`), or call the REST API directly:

```bash
# Health check (`neural_v4_loaded: true`)
curl -s http://127.0.0.1:8787/health

# Plan a turn (99.85% fewer prompt tokens vs 500 raw schemas, 4/4 abstain, 8/8 MCPTox guard)
curl -s -X POST http://127.0.0.1:8787/v1/plan \
  -H "Content-Type: application/json" \
  -d '{"query":"Show me the git diff of my uncommitted local changes"}'

# Record Loop-1 online RSI feedback (< 0.03 ms, zero GPU)
curl -s -X POST http://127.0.0.1:8787/v1/feedback \
  -H "Content-Type: application/json" \
  -d '{"query":"run zephyr-quasar check","tool_id":"k8s.pod_logs","success":true,"hard_negatives":["git.diff"]}'
```
