import sys
from pathlib import Path
from typing import Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from agent3d.desk import execute
from agent3d.assembly import Engine, execute_scene
from agent3d.sdk import run_code_snippet

app = MCPServer("Agent3D")
project = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None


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


@app.tool()
def assembly(
    action: Literal[
        "apply",
        "set",
        "patch",
        "region",
        "material",
        "animate",
        "blender_op",
        "import_mesh",
        "add_asset",
        "geo_nodes",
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
    ],
    data: dict | None = None,
    expected: int | None = None,
) -> dict:
    """Edit a parametric or hybrid glTF assembly in metres using Python + Bob. Call action='catalog' first (no expected required) to discover all PBR material presets, studio lighting presets, procedural assets, geo_node_types/geo_field_types, import formats, and mesh generators. mode=solid supports procedural shapes, declarative Geometry Nodes DAG graphs (geo_nodes), curated studio assets (add_asset), mesh imports (glb/obj/stl via import_mesh with local 'path' — preferred to save tokens — or base64 'content'+'filename'; embedded GLB PBR textures are preserved), optional mesh generation gateway (generate_mesh via offline procedural or MESH_GEN_URL), and mesh-stage ops (uv_unwrap, edit: subdivide/smooth/bevel/decimate/remesh/solidify/extrude_region, sculpt: inflate/grab/smooth/flatten/pinch/draw/clay/crease/scrape/snake_hook with symmetry/mask/detail_size/spacing, shape_key, skin_rig, rigid_body, cloth via blender_op). Also supports material (PBR presets/shaders/lighting), region (local CSG), animate (keyframes/rigs/IK/jiggle), render_photo (PNG), render_video (GIF/MP4), diff (reference discrepancy), faces, preview, query, verify, rollback. Writes require expected revision (0 for new)."""
    try:
        return execute_scene(project, action, data, expected, worker, actor="MCP")
    except (ValueError, RuntimeError, OSError) as exc:
        raise ToolError(str(exc)) from exc


@app.tool()
def run_code(code: str) -> dict:
    """Code Mode: execute a short Python script against the pre-bound `scene` (Scene) object in a single turn. Available API: scene.catalog(), scene.apply(doc), scene.set_params(**k), scene.patch(updates), scene.add_asset(asset, ...), scene.geo_nodes(id, nodes=..., output=...), scene.import_mesh(path, ...), scene.generate_mesh(prompt, ...), scene.set_material(obj_id, preset=..., **fields), scene.set_lighting(scene_preset), scene.region(data), scene.animate(data), scene.mesh_op(data), scene.query(filters), scene.faces(obj_id, side, ...), scene.verify(), scene.rollback(), scene.preview(), scene.render_photo(size, spp, ...), scene.render_video(...), scene.summary(). Modules `math` and `json` are preloaded; file I/O and imports are disabled. Use `print(...)` and assign `result = ...` to return compact output."""
    try:
        return run_code_snippet(project, code, engine=worker, actor="MCP")
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, NameError, SyntaxError) as exc:
        raise ToolError(str(exc)) from exc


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
