"""Code Mode Python SDK and sandboxed snippet runner for Agent3D.

Allows AI agents (Codex, Claude Code, Antigravity) to compose multi-step
3D scenes, loops, calculations, imports, and renders in a single Python turn
while keeping all transactional guarantees (expected revisions, SHA-256,
glb_tools verification, and rollback).
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

from agent3d.assembly import Engine, execute_scene
from agent3d.desk import require


class Scene:
    """High-level transactional handle over an Agent3D assembly directory."""

    def __init__(self, project: str | Path, actor: str = "SDK", engine: Engine | None = None):
        self.root = Path(project).resolve()
        self.actor = actor
        self._owns_engine = engine is None
        self._engine = engine if engine is not None else Engine()

    def __enter__(self) -> "Scene":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_engine and self._engine is not None:
            self._engine.close()
            self._engine = None

    @property
    def revision(self) -> int:
        head = self.root / "assembly.json"
        if not head.exists():
            return 0
        return len(json.loads(head.read_text(encoding="utf-8")))

    def _exp(self, expected: int | None) -> int:
        return self.revision if expected is None else expected

    def _run(self, action: str, data: dict[str, Any] | None = None, expected: int | None = None) -> dict[str, Any]:
        return execute_scene(self.root, action, data, expected, engine=self._engine, actor=self.actor)

    def catalog(self) -> dict[str, Any]:
        return self._run("catalog")

    def apply(self, doc: dict[str, Any], expected: int | None = None) -> dict[str, Any]:
        return self._run("apply", doc, self._exp(expected))

    def set_params(self, expected: int | None = None, **params: Any) -> dict[str, Any]:
        return self._run("set", params, self._exp(expected))

    def patch(self, updates: dict[str, Any], expected: int | None = None) -> dict[str, Any]:
        return self._run("patch", updates, self._exp(expected))

    def add_asset(
        self,
        asset: str,
        id: str | None = None,
        at: list[float] | None = None,
        rotate: list[float] | None = None,
        scale: float | list[float] | None = None,
        material: dict[str, Any] | None = None,
        color: str | None = None,
        metallic: float | None = None,
        group: str | None = None,
        expected: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"asset": asset}
        for k, v in (
            ("id", id),
            ("at", at),
            ("rotate", rotate),
            ("scale", scale),
            ("material", material),
            ("color", color),
            ("metallic", metallic),
            ("group", group),
        ):
            if v is not None:
                payload[k] = v
        return self._run("add_asset", payload, self._exp(expected))

    def import_mesh(
        self,
        path: str | Path,
        id: str | None = None,
        at: list[float] | None = None,
        rotate: list[float] | None = None,
        scale: float | list[float] | None = None,
        material: dict[str, Any] | None = None,
        color: str | None = None,
        metallic: float | None = None,
        group: str | None = None,
        expected: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"path": str(path)}
        for k, v in (
            ("id", id),
            ("at", at),
            ("rotate", rotate),
            ("scale", scale),
            ("material", material),
            ("color", color),
            ("metallic", metallic),
            ("group", group),
        ):
            if v is not None:
                payload[k] = v
        return self._run("import_mesh", payload, self._exp(expected))

    def generate_mesh(
        self,
        prompt: str,
        provider: str = "auto",
        fmt: str = "obj",
        id: str | None = None,
        at: list[float] | None = None,
        rotate: list[float] | None = None,
        scale: float | list[float] | None = None,
        material: dict[str, Any] | None = None,
        expected: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "provider": provider,
            "format": fmt,
        }
        for k, v in (
            ("id", id),
            ("at", at),
            ("rotate", rotate),
            ("scale", scale),
            ("material", material),
        ):
            if v is not None:
                payload[k] = v
        return self._run("generate_mesh", payload, self._exp(expected))

    def set_material(
        self,
        obj_id: str,
        preset: str | None = None,
        expected: int | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": obj_id, **fields}
        if preset is not None:
            payload["preset"] = preset
        return self._run("material", payload, self._exp(expected))

    def set_lighting(self, scene_preset: str, expected: int | None = None) -> dict[str, Any]:
        return self._run("material", {"scene_preset": scene_preset}, self._exp(expected))

    def region(self, data: dict[str, Any], expected: int | None = None) -> dict[str, Any]:
        return self._run("region", data, self._exp(expected))

    def animate(self, data: dict[str, Any], expected: int | None = None) -> dict[str, Any]:
        return self._run("animate", data, self._exp(expected))

    def mesh_op(self, data: dict[str, Any], expected: int | None = None) -> dict[str, Any]:
        return self._run("blender_op", data, self._exp(expected))

    def sculpt(
        self,
        obj_id: str,
        brush: str,
        at: list[float] | None = None,
        strokes: list[list[float]] | None = None,
        radius: float = 0.15,
        strength: float = 0.5,
        delta: list[float] | None = None,
        falloff: str = "smooth",
        symmetry: list[str] | None = None,
        mask: dict[str, Any] | None = None,
        detail_size: float | None = None,
        spacing: float | None = None,
        expected: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "sculpt",
            "id": obj_id,
            "brush": brush,
            "radius": radius,
            "strength": strength,
            "falloff": falloff,
        }
        if at is not None:
            payload["at"] = at
        if strokes is not None:
            payload["strokes"] = strokes
        if delta is not None:
            payload["delta"] = delta
        if symmetry is not None:
            payload["symmetry"] = symmetry
        if mask is not None:
            payload["mask"] = mask
        if detail_size is not None:
            payload["detail_size"] = detail_size
        if spacing is not None:
            payload["spacing"] = spacing
        return self.mesh_op(payload, expected=expected)

    def skin_rig(
        self,
        obj_id: str,
        preset: str | None = None,
        bones: list[dict[str, Any]] | None = None,
        size: float = 1.0,
        mode: str = "capsule",
        falloff: float = 4.0,
        frames: int = 24,
        fps: int = 24,
        clip: str | None = None,
        keyframes: dict[str, Any] | None = None,
        ik: list[dict[str, Any]] | None = None,
        constraints: list[dict[str, Any]] | None = None,
        expected: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "skin_rig",
            "id": obj_id,
            "mode": mode,
            "falloff": falloff,
            "frames": frames,
            "fps": fps,
        }
        if preset is not None:
            payload["preset"] = preset
            payload["size"] = size
        if bones is not None:
            payload["bones"] = bones
        if clip is not None:
            payload["clip"] = clip
        if keyframes is not None:
            payload["keyframes"] = keyframes
        if ik is not None:
            payload["ik"] = ik
        if constraints is not None:
            payload["constraints"] = constraints
        return self.mesh_op(payload, expected=expected)

    def geo_nodes(
        self,
        id: str,
        nodes: dict[str, Any] | None = None,
        output: str | None = None,
        at: list[float] | None = None,
        rotate: list[float] | None = None,
        scale: float | list[float] | None = None,
        material: dict[str, Any] | None = None,
        color: str | None = None,
        metallic: float | None = None,
        group: str | None = None,
        avoid: list[str] | None = None,
        delete: bool = False,
        expected: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": id}
        if delete:
            payload["delete"] = True
        else:
            if nodes is not None:
                payload["nodes"] = nodes
            if output is not None:
                payload["output"] = output
            for k, v in (
                ("at", at),
                ("rotate", rotate),
                ("scale", scale),
                ("material", material),
                ("color", color),
                ("metallic", metallic),
                ("group", group),
                ("avoid", avoid),
            ):
                if v is not None:
                    payload[k] = v
        return self._run("geo_nodes", payload, self._exp(expected))

    def query(self, filters: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._run("query", filters or {})

    def faces(
        self,
        obj_id: str,
        side: str,
        outer: bool = False,
        degrees: float = 1.0,
        expected_count: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": obj_id,
            "side": side,
            "outer": outer,
            "degrees": degrees,
        }
        if expected_count is not None:
            payload["expected_count"] = expected_count
        return self._run("faces", payload)

    def verify(self) -> dict[str, Any]:
        return self._run("verify")

    def rollback(self, expected: int | None = None) -> dict[str, Any]:
        return self._run("rollback", None, self._exp(expected))

    def preview(self) -> dict[str, Any]:
        return self._run("preview")

    def render_photo(
        self,
        size: str = "800x600",
        spp: int = 32,
        camera: dict[str, Any] | None = None,
        photo: bool | None = None,
        transparent: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"size": size, "spp": spp, "transparent": transparent}
        if camera is not None:
            payload["camera"] = camera
        if photo is not None:
            payload["photo"] = photo
        return self._run("render_photo", payload)

    def render_video(
        self,
        fmt: str = "gif",
        frames: int = 24,
        size: str = "480x360",
        clip: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"format": fmt, "frames": frames, "size": size}
        if clip is not None:
            payload["clip"] = clip
        return self._run("render_video", payload)

    def summary(self) -> dict[str, Any]:
        head = self.root / "assembly.json"
        if not head.exists():
            return {
                "revision": 0,
                "file": None,
                "params": {},
                "objects": [],
                "imports": [],
                "animated": False,
            }
        hist = json.loads(head.read_text())
        if not hist:
            return {
                "revision": 0,
                "file": None,
                "params": {},
                "objects": [],
                "imports": [],
                "animated": False,
            }
        last = hist[-1]
        spec = last.get("spec") or {}
        anim = last.get("animation") or {}
        return {
            "revision": last.get("revision", len(hist)),
            "file": last.get("file"),
            "params": spec.get("params") or {},
            "objects": sorted((spec.get("objects") or {}).keys()),
            "imports": sorted((spec.get("imports") or {}).keys()),
            "animated": bool(anim.get("animated")),
        }


def run_code_snippet(
    project: str | Path,
    code: str,
    engine: Engine | None = None,
    actor: str = "MCP",
    max_code_chars: int = 16000,
) -> dict[str, Any]:
    """Execute a restricted Python Code Mode snippet against a Scene instance."""
    require(
        isinstance(code, str) and 0 < len(code.strip()) <= max_code_chars,
        f"Provide Python code (1..{max_code_chars} chars)",
    )
    buf = io.StringIO()

    def _safe_print(*args, sep=" ", end="\n"):
        buf.write(sep.join(str(a) for a in args) + end)

    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "pow": pow,
        "print": _safe_print,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "ValueError": ValueError,
        "RuntimeError": RuntimeError,
        "KeyError": KeyError,
        "TypeError": TypeError,
    }

    with Scene(project, actor=actor, engine=engine) as scene:
        ns: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "scene": scene,
            "math": math,
            "json": json,
        }
        exec(compile(code, "<agent3d-codemode>", "exec"), ns, ns)  # noqa: S102
        raw_result = ns.get("result")
        safe_result = (
            json.loads(json.dumps(raw_result, default=str))
            if raw_result is not None
            else None
        )
        return {
            "revision": scene.revision,
            "stdout": buf.getvalue()[:8000],
            "result": safe_result,
            "summary": scene.summary(),
        }
