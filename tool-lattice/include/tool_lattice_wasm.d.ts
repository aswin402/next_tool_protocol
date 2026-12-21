/**
 * ToolLattice v0.0.7 — Zero-Dependency WebAssembly Edge ABI TypeScript Definitions.
 *
 * Load `tool_lattice.wasm` via standard `WebAssembly.instantiate(...)` in browsers,
 * Cloudflare Workers, Node.js, Bun, or Deno with zero `wasm-bindgen` or npm dependencies.
 */

export type PackedUtf8PtrLen = bigint;

export interface ToolLatticeWasmExports {
  memory: WebAssembly.Memory;
  tl_wasm_alloc(len: number): number;
  tl_wasm_dealloc(ptr: number, len: number): void;
  tl_wasm_version(): PackedUtf8PtrLen;
  tl_wasm_engine_new(cfgPtr: number, cfgLen: number): number;
  tl_wasm_engine_free(handle: number): void;
  tl_wasm_load_neural_v4(handle: number, tldPtr: number, tldLen: number): PackedUtf8PtrLen;
  tl_wasm_plan_turn_v4(handle: number, jsonPtr: number, jsonLen: number): PackedUtf8PtrLen;
  tl_wasm_register_tool(handle: number, jsonPtr: number, jsonLen: number): PackedUtf8PtrLen;
  tl_wasm_register_skill_md(handle: number, mdPtr: number, mdLen: number): PackedUtf8PtrLen;
  tl_wasm_hydrate_skill(handle: number, jsonPtr: number, jsonLen: number): PackedUtf8PtrLen;
  tl_wasm_plan_turn(handle: number, jsonPtr: number, jsonLen: number): PackedUtf8PtrLen;
  tl_wasm_record_feedback(handle: number, jsonPtr: number, jsonLen: number): PackedUtf8PtrLen;
  tl_wasm_export_state(handle: number): PackedUtf8PtrLen;
  tl_wasm_import_state(handle: number, jsonPtr: number, jsonLen: number): PackedUtf8PtrLen;
  tl_wasm_audit_summary(handle: number): PackedUtf8PtrLen;
}

export interface WasmPlanResponse {
  ok: boolean;
  turn_id?: number;
  ready_tools?: string[];
  locked_goals?: string[];
  compact_tokens?: number;
  rendered_frontier_compact?: string;
  kv_cache_hit?: boolean;
  error?: string;
}

export interface WasmAuditSummary {
  entries: number;
  head_hash: string;
  chain_valid: boolean;
  counts_by_kind: Record<string, number>;
  jsonl: string;
}
