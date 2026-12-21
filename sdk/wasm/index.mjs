/**
 * @next-tool-protocol/wasm — Zero-dependency WebAssembly Edge SDK.
 * Works in Node.js, Bun, Deno, Browsers, and Cloudflare Workers with 0 npm deps.
 */

const enc = new TextEncoder();
const dec = new TextDecoder();

export class NextToolWasmRouter {
  /** @param {any} exports @param {number} handle */
  constructor(exports, handle) {
    this._exp = exports;
    this._handle = handle;
    this.modelInfo = null;
  }

  /**
   * Instantiate `tool_lattice.wasm` and optionally load a `Lattice-Decide-10M` `.tld` buffer.
   * @param {{ wasmBytes: BufferSource, modelBytes?: Uint8Array | ArrayBuffer, workspace?: string }} opts
   */
  static async create({ wasmBytes, modelBytes = undefined, workspace = "/workspace" }) {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    const exp = instance.exports;
    const cfgBytes = enc.encode(JSON.stringify({ workspace }));
    const ptr = exp.tl_wasm_alloc(cfgBytes.length);
    new Uint8Array(exp.memory.buffer, ptr, cfgBytes.length).set(cfgBytes);
    const handle = exp.tl_wasm_engine_new(ptr, cfgBytes.length);
    exp.tl_wasm_dealloc(ptr, cfgBytes.length);
    if (!handle) {
      throw new Error("tl_wasm_engine_new failed");
    }
    const router = new NextToolWasmRouter(exp, handle);
    if (modelBytes) {
      router.loadModelBytes(modelBytes instanceof Uint8Array ? modelBytes : new Uint8Array(modelBytes));
    }
    return router;
  }

  _readPacked(packedBigInt) {
    const ptr = Number(packedBigInt >> 32n);
    const len = Number(packedBigInt & 0xffffffffn);
    if (len === 0) return "";
    const slice = new Uint8Array(this._exp.memory.buffer, ptr, len);
    const out = dec.decode(slice);
    this._exp.tl_wasm_dealloc(ptr, len);
    return out;
  }

  _callJson(fn, payloadObj) {
    const bytes = enc.encode(JSON.stringify(payloadObj));
    const ptr = this._exp.tl_wasm_alloc(bytes.length);
    new Uint8Array(this._exp.memory.buffer, ptr, bytes.length).set(bytes);
    const packed = fn(this._handle, ptr, bytes.length);
    this._exp.tl_wasm_dealloc(ptr, bytes.length);
    return JSON.parse(this._readPacked(packed));
  }

  version() {
    return this._readPacked(this._exp.tl_wasm_version());
  }

  /** @param {Uint8Array} tldBytes */
  loadModelBytes(tldBytes) {
    const ptr = this._exp.tl_wasm_alloc(tldBytes.length);
    new Uint8Array(this._exp.memory.buffer, ptr, tldBytes.length).set(tldBytes);
    const packed = this._exp.tl_wasm_load_neural_v4(this._handle, ptr, tldBytes.length);
    this._exp.tl_wasm_dealloc(ptr, tldBytes.length);
    const res = JSON.parse(this._readPacked(packed));
    if (!res.ok) {
      throw new Error(`Failed to load TLD2 in WASM: ${JSON.stringify(res)}`);
    }
    this.modelInfo = res;
    return res;
  }

  registerTool(tool) {
    const normalized = { ...tool, name: tool.name ?? tool.id };
    return this._callJson(this._exp.tl_wasm_register_tool.bind(this._exp), normalized);
  }

  plan(query, { budget = "slm_4k", worldPredicates = [] } = {}) {
    const res = this._callJson(this._exp.tl_wasm_plan_turn_v4.bind(this._exp), {
      query,
      budget,
      world_predicates: worldPredicates,
    });
    if (!res.ok) {
      throw new Error(`WASM plan failed: ${JSON.stringify(res)}`);
    }
    return res;
  }

  recordFeedback(query, toolId, { success = true, hardNegatives = [] } = {}) {
    return this._callJson(this._exp.tl_wasm_record_feedback.bind(this._exp), {
      query,
      tool_id: toolId,
      success,
      hard_negatives: hardNegatives,
    });
  }

  exportState() {
    return this._readPacked(this._exp.tl_wasm_export_state(this._handle));
  }

  importState(snapshotJson) {
    const bytes = enc.encode(snapshotJson);
    const ptr = this._exp.tl_wasm_alloc(bytes.length);
    new Uint8Array(this._exp.memory.buffer, ptr, bytes.length).set(bytes);
    const packed = this._exp.tl_wasm_import_state(this._handle, ptr, bytes.length);
    this._exp.tl_wasm_dealloc(ptr, bytes.length);
    return JSON.parse(this._readPacked(packed));
  }

  auditSummary() {
    return JSON.parse(this._readPacked(this._exp.tl_wasm_audit_summary(this._handle)));
  }

  free() {
    if (this._handle) {
      this._exp.tl_wasm_engine_free(this._handle);
      this._handle = 0;
    }
  }
}
