"""Zero-dependency ctypes wrapper around `libtool_lattice` C-ABI + `Lattice-Decide-10M` (`TLD2`)."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CHECKPOINTS: dict[str, dict[str, str]] = {
    "v8": {
        "filename": "lattice_decide_10m_v8_q8q4.tld",
        "url": "https://github.com/aswin402/next_tool_protocol/releases/download/v0.0.5/lattice_decide_10m_v8_q8q4.tld",
        "sha256": "503a1f11476487fb39a27eba9c855a5e7d89cecee54ebd0877ab2b215d2ee902",
    },
    "v6.3": {
        "filename": "lattice_decide_10m_v63_q8q4.tld",
        "url": "https://github.com/aswin402/next_tool_protocol/releases/download/v0.0.5/lattice_decide_10m_v63_q8q4.tld",
        "sha256": "f2d18e868aa8b12a50b5a5e6cec02660e9813a4ec4d0447619f040f08b93bd98",
    },
    "v4": {
        "filename": "lattice_decide_10m_v4_q4.tld",
        "url": "https://github.com/aswin402/next_tool_protocol/releases/download/v0.0.5/lattice_decide_10m_v4_q4.tld",
        "sha256": "96de44c0f27128741ac5f377de1cc27ce4fb6f28132e5e5c725ac2097070a865",
    },
}


def _default_lib_name() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return "libtool_lattice.dylib"
    if sys_name == "Windows":
        return "tool_lattice.dll"
    return "libtool_lattice.so"


def _find_library(lib_path: str | Path | None = None) -> Path:
    if lib_path is not None:
        p = Path(lib_path)
        if not p.exists():
            raise FileNotFoundError(f"ToolLattice shared library not found: {p}")
        return p
    env_p = os.environ.get("TOOL_LATTICE_LIB")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    name = _default_lib_name()
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "tool-lattice" / "target" / "release" / name,
        here.parents[3] / "tool-lattice" / "target" / "debug" / name,
        Path.cwd() / "tool-lattice" / "target" / "release" / name,
        Path.cwd() / name,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not find `{name}`. Build it via "
        "`RUSTFLAGS='-C target-cpu=native' cargo build --manifest-path tool-lattice/Cargo.toml --release --lib` "
        "or pass `lib_path=...`."
    )


def ensure_checkpoint(
    model: str | Path = "v8",
    cache_dir: str | Path | None = None,
    auto_download: bool = True,
) -> Path:
    """Resolve a local `.tld` path or download & SHA-256 verify a named checkpoint (`v8`, `v6.3`, `v4`)."""
    p = Path(model)
    if p.exists():
        return p
    if str(model) not in CHECKPOINTS:
        raise FileNotFoundError(f"Unknown model `{model}` (file missing and not in {list(CHECKPOINTS)})")
    spec = CHECKPOINTS[str(model)]
    here = Path(__file__).resolve()
    repo_local = here.parents[3] / "model" / "checkpoints" / spec["filename"]
    if repo_local.exists():
        return repo_local
    cdir = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "next_tool_protocol"
    dst = cdir / spec["filename"]
    if not dst.exists():
        if not auto_download:
            raise FileNotFoundError(f"Checkpoint not cached at {dst} and auto_download=False")
        cdir.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        urllib.request.urlretrieve(spec["url"], tmp)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if digest != spec["sha256"]:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {spec['filename']}: got {digest}, expected {spec['sha256']}")
        tmp.replace(dst)
    return dst


@dataclass
class PlanResult:
    selected: list[str]
    abstained: bool
    abstain_prob: float
    guard_flagged: bool
    guard_prob: float
    mode: str
    raw: dict[str, Any]


class NextToolRouter:
    """Zero-dependency Python client for `ToolLattice + Lattice-Decide-10M`."""

    def __init__(
        self,
        model: str | Path | None = "v8",
        workspace: str = "/workspace",
        lib_path: str | Path | None = None,
        auto_download: bool = True,
    ) -> None:
        self._lib = ctypes.CDLL(str(_find_library(lib_path)))
        self._bind()
        self._engine = self._lib.tl_engine_new(workspace.encode("utf-8"))
        if not self._engine:
            raise RuntimeError("tl_engine_new returned NULL")
        self.model_info: dict[str, Any] | None = None
        if model is not None:
            self.load_model(ensure_checkpoint(model, auto_download=auto_download))

    def _bind(self) -> None:
        lib = self._lib
        lib.tl_version.argtypes = []
        lib.tl_version.restype = ctypes.c_char_p
        lib.tl_engine_new.argtypes = [ctypes.c_char_p]
        lib.tl_engine_new.restype = ctypes.c_void_p
        lib.tl_engine_free.argtypes = [ctypes.c_void_p]
        lib.tl_engine_free.restype = None
        lib.tl_string_free.argtypes = [ctypes.c_void_p]
        lib.tl_string_free.restype = None

        lib.tl_register_tool_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.tl_register_tool_json.restype = ctypes.c_void_p
        lib.tl_load_neural_v4.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.tl_load_neural_v4.restype = ctypes.c_void_p
        lib.tl_load_neural_v4_bytes.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.tl_load_neural_v4_bytes.restype = ctypes.c_void_p
        lib.tl_plan_turn_v4_json.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        lib.tl_plan_turn_v4_json.restype = ctypes.c_void_p
        lib.tl_record_feedback.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_bool,
            ctypes.c_char_p,
        ]
        lib.tl_record_feedback.restype = ctypes.c_int32
        lib.tl_export_state_json.argtypes = [ctypes.c_void_p]
        lib.tl_export_state_json.restype = ctypes.c_void_p
        lib.tl_import_state_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.tl_import_state_json.restype = ctypes.c_int32

    def _consume_json(self, ptr: int) -> dict[str, Any]:
        if not ptr:
            raise RuntimeError("ToolLattice C-ABI returned NULL string")
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8")
            return json.loads(raw)
        finally:
            self._lib.tl_string_free(ptr)

    @property
    def version(self) -> str:
        return self._lib.tl_version().decode("utf-8")

    def load_model(self, tld_path: str | Path) -> dict[str, Any]:
        res = self._consume_json(self._lib.tl_load_neural_v4(self._engine, str(tld_path).encode("utf-8")))
        if not res.get("ok"):
            raise RuntimeError(f"Failed to load TLD2 model: {res}")
        self.model_info = res
        return res

    def load_model_bytes(self, data: bytes) -> dict[str, Any]:
        res = self._consume_json(self._lib.tl_load_neural_v4_bytes(self._engine, data, len(data)))
        if not res.get("ok"):
            raise RuntimeError(f"Failed to load TLD2 bytes: {res}")
        self.model_info = res
        return res

    def register_tool(
        self,
        tool_id: str,
        description: str,
        *,
        input_schema: dict[str, Any] | None = None,
        read_only: bool = True,
        destructive: bool = False,
    ) -> dict[str, Any]:
        if "." in tool_id:
            server, name = tool_id.split(".", 1)
        else:
            server, name = "tool", tool_id
        payload: dict[str, Any] = {
            "server": server,
            "name": name,
            "description": description,
            "inputSchema": input_schema or {"type": "object", "properties": {}},
            "annotations": {
                "readOnlyHint": bool(read_only),
                "destructiveHint": bool(destructive),
            },
        }
        res = self._consume_json(
            self._lib.tl_register_tool_json(self._engine, json.dumps(payload).encode("utf-8"))
        )
        if not res.get("ok") and "poison" in str(res.get("error", "")).lower():
            res["quarantined"] = True
        return res

    def register_openai_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Register standard OpenAI `[{"type":"function","function":{"name":...,"description":...,"parameters":...}}]` schemas."""
        out = []
        for item in tools:
            fn = item.get("function", item)
            out.append(
                self.register_tool(
                    fn["name"],
                    fn.get("description", ""),
                    input_schema=fn.get("parameters"),
                )
            )
        return out

    def plan(
        self,
        query: str,
        *,
        world_predicates: list[str] | None = None,
        budget: str = "slm_4k",
    ) -> PlanResult:
        preds_b = json.dumps(world_predicates or []).encode("utf-8")
        res = self._consume_json(
            self._lib.tl_plan_turn_v4_json(
                self._engine,
                query.encode("utf-8"),
                preds_b,
                budget.encode("utf-8"),
            )
        )
        if not res.get("ok"):
            raise RuntimeError(f"plan failed: {res}")
        return PlanResult(
            selected=list(res.get("selected", [])),
            abstained=bool(res.get("abstained", False)),
            abstain_prob=float(res.get("abstain_prob", 0.0)),
            guard_flagged=bool(res.get("guard_flagged", False)),
            guard_prob=float(res.get("guard_prob", 0.0)),
            mode=str(res.get("mode", "")),
            raw=res,
        )

    def record_feedback(
        self,
        query: str,
        tool_id: str,
        *,
        success: bool = True,
        hard_negatives: list[str] | None = None,
    ) -> bool:
        negs_b = json.dumps(hard_negatives or []).encode("utf-8")
        rc = self._lib.tl_record_feedback(
            self._engine,
            query.encode("utf-8"),
            tool_id.encode("utf-8"),
            bool(success),
            negs_b,
        )
        return rc == 0

    def export_state(self) -> str:
        ptr = self._lib.tl_export_state_json(self._engine)
        if not ptr:
            raise RuntimeError("tl_export_state_json returned NULL")
        try:
            return ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8")
        finally:
            self._lib.tl_string_free(ptr)

    def import_state(self, snapshot_json: str) -> bool:
        return self._lib.tl_import_state_json(self._engine, snapshot_json.encode("utf-8")) == 0

    def close(self) -> None:
        if getattr(self, "_engine", None):
            self._lib.tl_engine_free(self._engine)
            self._engine = None

    def __enter__(self) -> NextToolRouter:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
