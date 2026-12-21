export interface WasmModelInfo {
  ok: boolean;
  arch: "dual_stream_v4" | "dual_stream_v7" | string;
  vocab_size: number;
}

export interface WasmNeuralPlanResult {
  ok: boolean;
  selected: string[];
  abstained: boolean;
  abstain_prob: number;
  guard_flagged: boolean;
  guard_prob: number;
  mode: string;
}

export interface ToolRegistrationInput {
  name?: string;
  id?: string;
  description: string;
  inputSchema?: Record<string, unknown>;
  read_only?: boolean;
  preconditions?: string[];
  add_effects?: string[];
  anti_patterns?: string[];
}

export declare class NextToolWasmRouter {
  modelInfo: WasmModelInfo | null;
  static create(opts: {
    wasmBytes: BufferSource;
    modelBytes?: Uint8Array | ArrayBuffer;
    workspace?: string;
  }): Promise<NextToolWasmRouter>;
  version(): string;
  loadModelBytes(tldBytes: Uint8Array): WasmModelInfo;
  registerTool(tool: ToolRegistrationInput): Record<string, unknown>;
  plan(
    query: string,
    opts?: { budget?: "slm_4k" | "slm_8k" | "llm_128k"; worldPredicates?: string[] },
  ): WasmNeuralPlanResult;
  recordFeedback(
    query: string,
    toolId: string,
    opts?: { success?: boolean; hardNegatives?: string[] },
  ): Record<string, unknown>;
  exportState(): string;
  importState(snapshotJson: string): Record<string, unknown>;
  auditSummary(): {
    entries: number;
    head_hash: string;
    chain_valid: boolean;
    counts_by_kind: Record<string, number>;
    jsonl: string;
  };
  free(): void;
}
