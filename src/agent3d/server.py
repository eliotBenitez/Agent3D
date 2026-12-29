import json
import sys
import threading
from pathlib import Path
from typing import Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from agent3d.api_registry import (
    API_VERSION,
    describe_operation,
    generate_mcp_schemas,
    generate_run_code_description,
    get_capabilities,
    get_schema,
    list_operations,
    search_operations,
)
from agent3d.assembly import Engine, execute_scene
from agent3d.desk import execute
from agent3d.errors import classify_error, list_error_codes
from agent3d.sdk import Scene, run_code_snippet

app = MCPServer("Agent3D")
project = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None


def _raise_tool_error(exc: BaseException) -> None:
    payload = classify_error(exc)
    raise ToolError(json.dumps(payload, ensure_ascii=False)) from exc


@app.tool()
def desk(
    action: Literal["init", "resize", "status", "verify", "rollback"],
    height: float | None = None,
    expected: int | None = None,
) -> dict:
    """Manage a desk with a supported monitor. Height in metres. For resize and rollback pass expected=current revision."""
    if action in ("resize", "rollback") and expected is None:
        raise ToolError("Provide expected revision")
    try:
        return execute(project, action, height, expected)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


worker = Engine()
session_lock = threading.RLock()


@app.tool()
def assembly(
    action: Literal[
        "apply",
        "set",
        "patch",
        "region",
        "material",
        "animate",
        "mesh_op",
        "blender_op",
        "import_mesh",
        "add_asset",
        "modifier", "shader_nodes", "geo_nodes",
        "generate_mesh",
        "faces",
        "catalog",
        "diff",
        "preview",
        "render_video",
        "render_photo",
        "query",
        "verify",
        "rollback",
        "restore",
    ],
    data: dict | None = None,
    expected: int | None = None,
) -> dict:
    """Edit a parametric or hybrid glTF assembly in metres using native Python + manifold3d + Embree/Vulkan (zero Blender, zero Bob). Call discover(operation='list') or assembly(action='catalog') to inspect schemas, capabilities, presets, assets, modifiers, and geo/shader nodes. Use mesh_op (blender_op kept as legacy alias) for mesh-stage operations and restore (data={'revision': N}) to atomically restore any prior revision. Writes require expected revision (0 for new)."""
    try:
        with session_lock:
            return execute_scene(project, action, data, expected, worker, actor="MCP")
    except (ValueError, RuntimeError, OSError) as exc:
        _raise_tool_error(exc)


@app.tool(description=generate_run_code_description())
def run_code(code: str, stdout_offset: int = 0, stdout_limit: int = 8000) -> dict:
    try:
        with session_lock:
            return run_code_snippet(
                project,
                code,
                engine=worker,
                actor="MCP",
                stdout_offset=stdout_offset,
                stdout_limit=stdout_limit,
            )
    except (
        ValueError,
        RuntimeError,
        OSError,
        KeyError,
        TypeError,
        NameError,
        SyntaxError,
        ImportError,
    ) as exc:
        _raise_tool_error(exc)


@app.tool()
def discover(
    operation: Literal[
        "list",
        "describe",
        "schema",
        "mcp_schemas",
        "capabilities",
        "search",
        "validate_call",
        "errors",
        "version",
        "read_stdout",
    ] = "list",
    name: str | None = None,
    query: str | None = None,
    params: dict | None = None,
    category: str | None = None,
    limit: int = 8,
    stdout_id: str | None = None,
    offset: int = 0,
) -> dict:
    """Self-description and discovery API for Agent3D SDK & MCP. Inspect operations, JSON Schemas, backend capabilities, error codes, validate calls without executing, search by intent, or read paginated Code Mode stdout."""
    try:
        with session_lock:
            if operation == "version":
                return {"api_version": API_VERSION}
            if operation == "list":
                return {"api_version": API_VERSION, "operations": list_operations(category=category)}
            if operation == "describe":
                return describe_operation(name or "")
            if operation == "schema":
                return get_schema(name)
            if operation == "mcp_schemas":
                return generate_mcp_schemas()
            if operation == "capabilities":
                return get_capabilities()
            if operation == "search":
                return {"query": query, "results": search_operations(query or "", limit=limit)}
            if operation == "errors":
                return {"api_version": API_VERSION, "errors": list_error_codes()}
            if operation == "validate_call":
                scene = Scene(project, actor="MCP", engine=worker)
                return scene.validate_call(name or "", params or {})
            if operation == "read_stdout":
                scene = Scene(project, actor="MCP", engine=worker)
                return scene.read_stdout(stdout_id or "", offset=offset, limit=limit if limit != 8 else 8000)
            raise ValueError(f"Unknown discover operation: {operation}")
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        _raise_tool_error(exc)


@app.tool()
def job(
    operation: Literal[
        "submit",
        "status",
        "progress",
        "cancel",
        "pause",
        "resume",
        "result",
        "logs",
        "list",
    ],
    action: str | None = None,
    data: dict | None = None,
    job_id: str | None = None,
    priority: int = 0,
    timeout: float = 30.0,
) -> dict:
    """Manage asynchronous background jobs (renders, verifications, builds) with priority queue, pause/resume/cancel, progress, and persistent logs."""
    try:
        with session_lock:
            scene = Scene(project, actor="MCP", engine=worker)
            jm = scene.jobs
            if operation == "list":
                return {"jobs": jm.list()}
            if operation == "submit":
                handle = jm.submit(action or "", data or {}, priority=priority)
                return handle.status()
            if not job_id:
                raise ValueError("Provide job_id")
            if operation == "status":
                return jm.status(job_id)
            if operation == "progress":
                return jm.progress(job_id)
            if operation == "cancel":
                return jm.cancel(job_id)
            if operation == "pause":
                return jm.pause(job_id)
            if operation == "resume":
                return jm.resume(job_id)
            if operation == "logs":
                return {"job_id": job_id, "logs": jm.logs(job_id)}
            if operation == "result":
                return {"job_id": job_id, "result": jm.result(job_id, timeout=timeout)}
            raise ValueError(f"Unknown job operation: {operation}")
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        _raise_tool_error(exc)


@app.tool()
def agent_session(
    operation: Literal[
        "status",
        "close",
        "reload",
        "discard",
        "commit",
        "undo",
        "redo",
        "save_draft",
        "load_draft",
        "patch",
        "add_asset",
        "mesh_op",
        "geo_nodes",
        "region",
        "animate",
        "set_lighting",
        "graph",
        "describe",
        "select",
        "recipes", "modifier", "shader_nodes", "annotate",
        "anchor",
        "distance",
        "collisions",
        "section",
        "sample_surface",
        "raycast",
        "pick",
        "check_visibility",
        "check_support",
        "place",
        "move",
        "move_light",
        "update_material",
        "camera",
        "set_params",
        "preview",
        "mask",
        "dashboard",
        "pixel",
        "inspect",
        "compare_backends",
        "compare",
        "suggest_camera",
        "openings",
        "physics",
        "closest_point",
        "component",
        "self_intersections",
    ],
    data: dict | None = None,
    session: str = "default",
    expected: int | None = None,
    generation: int | None = None,
) -> dict:
    """Resident scene draft shared with scene.session(name=...) in Code Mode.
    Pass method kwargs in data, e.g. pick {x,y,size:[640,400]}, move {name,delta:[0,0,1]},
    preview {size:[640,400],spp:4,backend:"gpu",passes:true,exr:true}. Edit modifier {name,key,type,enabled,index}, shader_nodes {name,graph}, inspect recipes {name}. Inspect, then commit with expected
    base revision. Optional generation guards concurrent draft changes. Close discards edits.
    """
    with session_lock:
        try:
            scene = Scene(project, actor="MCP", engine=worker)
            current = worker.sessions.get((scene.root, session))
            if generation is not None and (not current or current.generation != generation):
                raise ValueError("Stale draft generation")
            if operation == "close":
                scene.close_session(session)
                return {"closed": True}
            if operation == "commit" and expected is None:
                raise ValueError("Provide expected revision")
            if operation == "discard" and current and not current.closed:
                if expected not in (None, current.base):
                    raise ValueError("Stale revision")
                return current.discard()
            if operation == "reload" and current and not current.closed:
                return current.reload(expected)
            draft = scene.session(name=session, expected=expected)
            result = getattr(draft, operation)(**(data or {}))
            return {"session": session, **draft.status(), "result": result}
        except (ValueError, TypeError, RuntimeError, OSError, KeyError, ImportError) as exc:
            _raise_tool_error(exc)


def main():
    global project
    if len(sys.argv) < 2:
        raise SystemExit("Usage: agent3d-mcp <project_dir>")
    project = Path(sys.argv[1]).resolve()
    try:
        app.run()
    finally:
        worker.close()


if __name__ == "__main__":
    main()
