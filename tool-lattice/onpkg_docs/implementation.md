# `tool-lattice` Implementation Plan

- **Architecture:** Zero-dependency pure-Rust 6-layer mathematical tool management library (`src/lib.rs`) + reproducible benchmark & inspection CLI (`src/main.rs`).
- **Completed Iterations (v0.1.0, Rounds 1–5):**
  1. Zero-Trust Registry (`src/registry.rs`, `src/crypto.rs`): FIPS 180-4 SHA-256 ETDI pinning, deterministic `BTreeMap` order, `ToolFilter` (`Deny > Allow`), offline sibling collision audit.
  2. Multi-Field Inverted-Posting Index (`src/index.rs`): TDWA-BM25+ + CountSketch 128-D subword embeddings (`SemanticEmbedder` trait), path-literal normalization, distinguishing-negation anti-patterns, clause extraction.
  3. Formal Logic Lattice (`src/logic.rs`): `WorldState` precondition masking, `MiniScope` hierarchical capability subsumption, lazy Horn-clause backward chaining.
  4. Online Graph & Goldilocks Optimizer (`src/graph.rs`, `src/goldilocks.rs`): Markov transition graph + Beta-Bernoulli circuit breaker; Clause+Aspect Submodular Facility Location + Jevons-invariant cognitive branching penalty + Leskovec Step-1 anchor.
  5. Compact TSCG Compiler & Two-Plane KV-Cache Wire (`src/compiler.rs`, `src/wire.rs`): ~60% schema token compression, SLM-friendly argument canonicalizer, Plane-0 `WireCommitment`, Plane-1 append-only `SessionEventLog` (`surfaceOp` + V3.2 turn-scoped reasoning retention + directional truncation).
  6. Security Kernel & Concurrency (`src/security.rs`, `src/scheduler.rs`, `src/harness.rs`): 3-stage `MCP-Guard` ingestion scanner, IFC product lattice + opaque `$ref_N` handles, `Progent` monotonic policies, `RwLock` parallel-read / exclusive-write batch scheduler.
- **Full Mathematical & Experimental Docs:** See [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md), [`docs/MATHEMATICS.md`](../docs/MATHEMATICS.md), and [`docs/EXPERIMENT_LOG.md`](../docs/EXPERIMENT_LOG.md).
