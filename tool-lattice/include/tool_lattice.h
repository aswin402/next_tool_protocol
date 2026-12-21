/*
 * ToolLattice C-ABI Header (v0.0.4)
 *
 * Embed ToolLattice's zero-dependency Rust engine in Python (ctypes),
 * Node/Bun (bun:ffi), Go (cgo), Swift, or C/C++ agent harnesses.
 *
 * Memory contract:
 *  - Every non-null `char*` returned by `tl_*_json()` MUST be freed with `tl_string_free()`.
 *  - `tl_version()` returns a static string and MUST NOT be freed.
 *  - `TlEngine*` returned by `tl_engine_new()` MUST be freed with `tl_engine_free()`.
 */

#ifndef TOOL_LATTICE_H
#define TOOL_LATTICE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TlEngine TlEngine;

const char *tl_version(void);

TlEngine *tl_engine_new(const char *workspace_root);
void tl_engine_free(TlEngine *engine);
void tl_string_free(char *s);

char *tl_register_tool_json(TlEngine *engine, const char *tool_json);
char *tl_plan_turn_json(
    TlEngine *engine,
    const char *query,
    const char *world_predicates_json,
    const char *budget_profile
);
int32_t tl_record_feedback(
    TlEngine *engine,
    const char *query,
    const char *tool_id,
    bool success,
    const char *hard_negatives_json
);
char *tl_export_state_json(const TlEngine *engine);
int32_t tl_import_state_json(TlEngine *engine, const char *state_json);

char *tl_load_neural_v4(TlEngine *engine, const char *tld_path);
char *tl_load_neural_v4_bytes(TlEngine *engine, const uint8_t *bytes, size_t len);
char *tl_plan_turn_v4_json(
    TlEngine *engine,
    const char *query,
    const char *world_predicates_json,
    const char *budget_profile
);

#ifdef __cplusplus
}
#endif

#endif /* TOOL_LATTICE_H */
