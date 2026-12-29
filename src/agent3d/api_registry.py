"""Single source of truth for Agent3D SDK & MCP self-description, JSON Schemas,
capabilities, semantic search, and dry-run call validation.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import re
import shutil
from dataclasses import dataclass, field
from typing import Any

from agent3d.errors import Agent3DError, list_error_codes

API_VERSION = "3.4.0"
SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"


@dataclass(frozen=True)
class ParamSpec:
    name: str
    type: str | tuple[str, ...]
    description: str
    required: bool = False
    default: Any = None
    has_default: bool = False
    unit: str | None = None
    minimum: float | int | None = None
    maximum: float | int | None = None
    min_length: int | None = None
    max_length: int | None = None
    enum: tuple[Any, ...] | None = None
    items_type: str | None = None
    min_items: int | None = None
    max_items: int | None = None

    def to_json_schema(self) -> dict[str, Any]:
        schema: dict[str, Any] = {
            "type": list(self.type) if isinstance(self.type, tuple) else self.type,
            "description": self.description,
        }
        if self.has_default:
            schema["default"] = self.default
        if self.unit:
            schema["x-unit"] = self.unit
        if self.minimum is not None:
            schema["minimum"] = self.minimum
        if self.maximum is not None:
            schema["maximum"] = self.maximum
        if self.min_length is not None:
            schema["minLength"] = self.min_length
        if self.max_length is not None:
            schema["maxLength"] = self.max_length
        if self.enum is not None:
            schema["enum"] = list(self.enum)
        if self.items_type is not None:
            schema["items"] = {"type": self.items_type}
        if self.min_items is not None:
            schema["minItems"] = self.min_items
        if self.max_items is not None:
            schema["maxItems"] = self.max_items
        return schema


@dataclass(frozen=True)
class OperationSpec:
    name: str
    category: str
    summary: str
    sdk_method: str
    mcp_tool: str
    mcp_action: str | None = None
    aliases: tuple[str, ...] = ()
    params: tuple[ParamSpec, ...] = ()
    returns: str = "dict"
    mutates_scene: bool = False
    requires_revision: bool = True
    requires_mode: str | None = None
    transaction_safe: bool = True
    compatible_with: tuple[str, ...] = ("sdk", "mcp", "codemode")
    tags: tuple[str, ...] = ()
    examples: tuple[dict[str, Any], ...] = ()
    error_codes: tuple[str, ...] = ("E_INVALID_ARGUMENT",)
    additional_properties: bool = False
    since: str = "2.0.0"

    def json_schema(self) -> dict[str, Any]:
        props = {p.name: p.to_json_schema() for p in self.params}
        req = [p.name for p in self.params if p.required]
        schema: dict[str, Any] = {
            "$schema": SCHEMA_DRAFT,
            "$id": f"https://agent3d.local/schemas/{API_VERSION}/{self.name}.json",
            "title": self.name,
            "description": self.summary,
            "type": "object",
            "properties": props,
            "additionalProperties": self.additional_properties,
            "x-api-version": API_VERSION,
            "x-sdk-method": self.sdk_method,
            "x-mcp-tool": self.mcp_tool,
        }
        if req:
            schema["required"] = req
        if self.mcp_action is not None:
            schema["x-mcp-action"] = self.mcp_action
        return schema

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "api_version": API_VERSION,
            "since": self.since,
            "category": self.category,
            "summary": self.summary,
            "sdk_method": self.sdk_method,
            "mcp_tool": self.mcp_tool,
            "mcp_action": self.mcp_action,
            "aliases": list(self.aliases),
            "mutates_scene": self.mutates_scene,
            "requires_revision": self.requires_revision,
            "requires_mode": self.requires_mode,
            "transaction_safe": self.transaction_safe,
            "compatible_with": list(self.compatible_with),
            "tags": list(self.tags),
            "returns": self.returns,
            "parameters": [
                {
                    "name": p.name,
                    "type": list(p.type) if isinstance(p.type, tuple) else p.type,
                    "required": p.required,
                    "default": p.default if p.has_default else None,
                    "has_default": p.has_default,
                    "unit": p.unit,
                    "minimum": p.minimum,
                    "maximum": p.maximum,
                    "enum": list(p.enum) if p.enum is not None else None,
                    "description": p.description,
                }
                for p in self.params
            ],
            "schema": self.json_schema(),
            "examples": list(self.examples),
            "error_codes": list(self.error_codes),
        }


def _build_registry() -> dict[str, OperationSpec]:
    ops: list[OperationSpec] = [
        # --- Discovery & Self-Description ---
        OperationSpec(
            name="scene.catalog",
            category="discovery",
            summary="List all material presets, lighting presets, procedural assets, modifiers, shader nodes, geo nodes, and import formats.",
            sdk_method="Scene.catalog",
            mcp_tool="assembly",
            mcp_action="catalog",
            aliases=("catalog",),
            requires_revision=False,
            tags=("catalog", "presets", "materials", "assets", "list", "discover"),
            examples=({"sdk": "scene.catalog()", "mcp": {"tool": "assembly", "action": "catalog"}},),
        ),
        OperationSpec(
            name="scene.help",
            category="discovery",
            summary="Return complete typed documentation, units, ranges, examples, and schema for an operation.",
            sdk_method="Scene.help",
            mcp_tool="discover",
            mcp_action="describe",
            aliases=("help", "discover.describe"),
            requires_revision=False,
            params=(
                ParamSpec("name", "string", "Operation name or alias (e.g. 'mesh.op', 'modifier.apply', 'scene.apply').", required=True, min_length=1),
            ),
            tags=("help", "docs", "describe", "discover", "introspection"),
            examples=({"sdk": "scene.help('scene.modifier')", "mcp": {"tool": "discover", "operation": "describe", "name": "scene.modifier"}},),
            error_codes=("E_UNKNOWN_OPERATION", "E_INVALID_ARGUMENT"),
            since="2.1.0",
        ),
        OperationSpec(
            name="scene.schema",
            category="discovery",
            summary="Return JSON Schema (Draft 2020-12) for an operation or all operations.",
            sdk_method="Scene.schema",
            mcp_tool="discover",
            mcp_action="schema",
            aliases=("schema", "discover.schema"),
            requires_revision=False,
            params=(
                ParamSpec("name", ("string", "null"), "Operation name, or null to return all schemas.", has_default=True, default=None),
            ),
            tags=("schema", "json-schema", "validation", "discover"),
            examples=({"sdk": "scene.schema('scene.render_photo')", "mcp": {"tool": "discover", "operation": "schema", "name": "scene.render_photo"}},),
            error_codes=("E_UNKNOWN_OPERATION",),
            since="2.1.0",
        ),
        OperationSpec(
            name="scene.capabilities",
            category="discovery",
            summary="Inspect available compute resources (CPU, GPU/Vulkan, optional packages) and backend limits.",
            sdk_method="Scene.capabilities",
            mcp_tool="discover",
            mcp_action="capabilities",
            aliases=("capabilities", "discover.capabilities"),
            requires_revision=False,
            tags=("capabilities", "hardware", "gpu", "vulkan", "cpu", "limits", "backend"),
            examples=({"sdk": "scene.capabilities()", "mcp": {"tool": "discover", "operation": "capabilities"}},),
            since="2.1.0",
        ),
        OperationSpec(
            name="scene.search",
            category="discovery",
            summary="Search SDK and MCP operations by natural-language intent or keywords.",
            sdk_method="Scene.search",
            mcp_tool="discover",
            mcp_action="search",
            aliases=("search", "discover.search"),
            requires_revision=False,
            params=(
                ParamSpec("query", "string", "Intent or keyword query (e.g. 'bevel edges', 'twisted cable', 'undo draft').", required=True, min_length=1),
                ParamSpec("limit", "integer", "Maximum results to return.", has_default=True, default=8, minimum=1, maximum=50),
            ),
            tags=("search", "find", "intent", "discover", "semantic"),
            examples=({"sdk": "scene.search('bevel metal edges')", "mcp": {"tool": "discover", "operation": "search", "query": "bevel metal edges"}},),
            since="2.1.0",
        ),
        OperationSpec(
            name="scene.validate_call",
            category="discovery",
            summary="Validate operation arguments and scene compatibility without executing or mutating the scene.",
            sdk_method="Scene.validate_call",
            mcp_tool="discover",
            mcp_action="validate_call",
            aliases=("validate_call", "discover.validate_call"),
            requires_revision=False,
            params=(
                ParamSpec("name", "string", "Operation name or alias to validate.", required=True, min_length=1),
                ParamSpec("params", "object", "Argument dictionary to validate against the operation schema.", has_default=True, default={}),
            ),
            tags=("validate", "dry-run", "preflight", "check", "schema"),
            examples=({"sdk": "scene.validate_call('scene.render_photo', {'size': '800x600', 'spp': 16})", "mcp": {"tool": "discover", "operation": "validate_call", "name": "scene.render_photo", "params": {"size": "800x600", "spp": 16}}},),
            error_codes=("E_UNKNOWN_OPERATION", "E_INVALID_ARGUMENT"),
            since="2.1.0",
        ),
        # --- Scene Document & Revisions ---
        OperationSpec(
            name="scene.apply",
            category="scene",
            summary="Apply a complete scene document (mode='solid' or support-graph) as a new atomic revision.",
            sdk_method="Scene.apply",
            mcp_tool="assembly",
            mcp_action="apply",
            aliases=("apply",),
            mutates_scene=True,
            requires_revision=False,
            params=(
                ParamSpec("mode", "string", "Scene specification mode.", has_default=True, default="solid", enum=("solid", "graph")),
                ParamSpec("params", "object", "Named numeric/string parameters referenced as '$name'.", has_default=True, default={}),
                ParamSpec("objects", "object", "Dictionary of procedural objects keyed by ID.", required=True),
                ParamSpec("imports", "object", "Optional imported mesh entries.", has_default=True, default={}),
                ParamSpec("scene", "object", "Optional lighting, camera, world, and render settings.", has_default=True, default={}),
            ),
            additional_properties=True,
            tags=("create", "init", "apply", "scene", "solid", "parametric", "document"),
            examples=({"sdk": "scene.apply({'mode': 'solid', 'params': {'w': 1.0}, 'objects': {'box': {'shape': ['box', '$w', 1.0, 1.0]}}})"},),
            error_codes=("E_INVALID_ARGUMENT", "E_STALE_REVISION"),
        ),
        OperationSpec(
            name="scene.set_params",
            category="scene",
            summary="Update declared parametric values in doc['params'] and rebuild affected geometry.",
            sdk_method="Scene.set_params",
            mcp_tool="assembly",
            mcp_action="set",
            aliases=("set", "set_params"),
            mutates_scene=True,
            additional_properties=True,
            tags=("params", "parametric", "dimensions", "resize", "update"),
            examples=({"sdk": "scene.set_params(radius=0.25, height=1.2)"},),
            error_codes=("E_INVALID_ARGUMENT", "E_STALE_REVISION", "E_NO_PROJECT"),
        ),
        OperationSpec(
            name="scene.patch",
            category="scene",
            summary="Patch fields on existing objects/imports or delete them by passing null.",
            sdk_method="Scene.patch",
            mcp_tool="assembly",
            mcp_action="patch",
            aliases=("patch",),
            mutates_scene=True,
            additional_properties=True,
            tags=("patch", "edit", "update", "delete", "object", "transform"),
            examples=({"sdk": "scene.patch({'box': {'color': '#3b82f6'}, 'old_obj': None})"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND", "E_STALE_REVISION"),
        ),
        OperationSpec(
            name="scene.query",
            category="query",
            summary="Query objects and parameters in the current scene with optional spatial/group filters.",
            sdk_method="Scene.query",
            mcp_tool="assembly",
            mcp_action="query",
            aliases=("query",),
            params=(
                ParamSpec("id", "string", "Filter by exact object ID."),
                ParamSpec("group", "string", "Filter by group name."),
                ParamSpec("shape", "string", "Filter by shape primitive type."),
                ParamSpec("on", "string", "Filter objects supported on a given object ID."),
                ParamSpec("near", "array", "3D reference point [x, y, z] for proximity query.", unit="m", items_type="number", min_items=3, max_items=3),
                ParamSpec("radius", "number", "Search radius around 'near'.", unit="m", minimum=0.0),
            ),
            tags=("query", "list", "objects", "bounds", "filter", "inspect"),
            examples=({"sdk": "scene.query({'group': 'furniture'})"},),
            error_codes=("E_NO_PROJECT", "E_INVALID_ARGUMENT"),
        ),
        OperationSpec(
            name="scene.verify",
            category="verification",
            summary="Verify exported GLB geometry integrity, transforms, volumes, materials, and contacts.",
            sdk_method="Scene.verify",
            mcp_tool="assembly",
            mcp_action="verify",
            aliases=("verify",),
            tags=("verify", "integrity", "geometry", "contacts", "check"),
            examples=({"sdk": "scene.verify()"},),
            error_codes=("E_NO_PROJECT", "E_DAMAGED_REVISION"),
        ),
        OperationSpec(
            name="scene.rollback",
            category="versioning",
            summary="Create a new revision restoring the immediately preceding revision (rev - 1).",
            sdk_method="Scene.rollback",
            mcp_tool="assembly",
            mcp_action="rollback",
            aliases=("rollback",),
            mutates_scene=True,
            tags=("rollback", "undo", "revision", "history"),
            examples=({"sdk": "scene.rollback()"},),
            error_codes=("E_STALE_REVISION", "E_INVALID_ARGUMENT"),
        ),
        OperationSpec(
            name="scene.restore",
            category="versioning",
            summary="Atomically restore any prior revision number (spec, GLB, and sidecars) as a new revision.",
            sdk_method="Scene.restore",
            mcp_tool="assembly",
            mcp_action="restore",
            aliases=("restore",),
            mutates_scene=True,
            params=(
                ParamSpec("revision", "integer", "1-based target revision number to restore.", required=True, minimum=1),
            ),
            tags=("restore", "revision", "history", "revert", "time-travel"),
            examples=({"sdk": "scene.restore(2)", "mcp": {"tool": "assembly", "action": "restore", "data": {"revision": 2}, "expected": 5}},),
            error_codes=("E_STALE_REVISION", "E_INVALID_ARGUMENT", "E_DAMAGED_REVISION"),
            since="2.1.0",
        ),
        # --- Modeling, Assets, Modifiers, Geo Nodes, Shaders ---
        OperationSpec(
            name="scene.add_asset",
            category="modeling",
            summary="Instantiate a curated procedural studio asset into the scene.",
            sdk_method="Scene.add_asset",
            mcp_tool="assembly",
            mcp_action="add_asset",
            aliases=("add_asset",),
            mutates_scene=True,
            requires_mode="solid",
            params=(
                ParamSpec("asset", "string", "Curated asset preset name (see scene.catalog()['assets']).", required=True),
                ParamSpec("id", "string", "Unique object ID."),
                ParamSpec("at", "array", "World position [x, y, z].", unit="m", items_type="number", min_items=3, max_items=3),
                ParamSpec("rotate", "array", "Euler XYZ rotation [rx, ry, rz].", unit="deg", items_type="number", min_items=3, max_items=3),
                ParamSpec("scale", ("number", "array"), "Uniform scale factor or [sx, sy, sz]."),
                ParamSpec("material", "object", "PBR material specification or preset."),
                ParamSpec("color", "string", "Hex color string '#RRGGBB'."),
                ParamSpec("metallic", "number", "Metallic factor 0..1.", minimum=0.0, maximum=1.0),
                ParamSpec("group", "string", "Logical object group name."),
            ),
            tags=("asset", "library", "furniture", "prop", "add", "instantiate"),
            examples=({"sdk": "scene.add_asset('crate_beveled', id='crate1', at=[0, 0, 0.2])"},),
            error_codes=("E_INVALID_ARGUMENT", "E_MODE_UNSUPPORTED", "E_STALE_REVISION"),
        ),
        OperationSpec(
            name="scene.import_mesh",
            category="io",
            summary="Import an external GLB, OBJ, or STL mesh file (preserving embedded GLB PBR textures).",
            sdk_method="Scene.import_mesh",
            mcp_tool="assembly",
            mcp_action="import_mesh",
            aliases=("import_mesh",),
            mutates_scene=True,
            requires_mode="solid",
            params=(
                ParamSpec("path", "string", "Local filesystem path to GLB/OBJ/STL file (preferred over base64)."),
                ParamSpec("content", "string", "Optional base64-encoded mesh bytes."),
                ParamSpec("filename", "string", "Filename with extension when passing base64 content."),
                ParamSpec("id", "string", "Unique import ID."),
                ParamSpec("at", "array", "World position [x, y, z].", unit="m", items_type="number", min_items=3, max_items=3),
                ParamSpec("rotate", "array", "Euler XYZ rotation.", unit="deg", items_type="number", min_items=3, max_items=3),
                ParamSpec("scale", ("number", "array"), "Uniform or per-axis scale."),
                ParamSpec("material", "object", "Optional material override."),
                ParamSpec("group", "string", "Logical group name."),
            ),
            tags=("import", "mesh", "glb", "obj", "stl", "load", "file"),
            examples=({"sdk": "scene.import_mesh('/path/to/chair.glb', id='chair', at=[0, 0, 0])"},),
            error_codes=("E_INVALID_ARGUMENT", "E_MODE_UNSUPPORTED", "E_STALE_REVISION"),
        ),
        OperationSpec(
            name="scene.generate_mesh",
            category="modeling",
            summary="Generate a mesh from a text prompt using the procedural or HTTP mesh gateway.",
            sdk_method="Scene.generate_mesh",
            mcp_tool="assembly",
            mcp_action="generate_mesh",
            aliases=("generate_mesh",),
            mutates_scene=True,
            requires_mode="solid",
            params=(
                ParamSpec("prompt", "string", "Text description of the mesh to generate.", required=True, min_length=1),
                ParamSpec("provider", "string", "Generator backend.", has_default=True, default="auto", enum=("auto", "procedural", "http")),
                ParamSpec("format", "string", "Mesh output format.", has_default=True, default="obj", enum=("obj", "glb", "stl")),
                ParamSpec("id", "string", "Unique import ID."),
                ParamSpec("at", "array", "World position [x, y, z].", unit="m", items_type="number", min_items=3, max_items=3),
                ParamSpec("rotate", "array", "Euler XYZ rotation.", unit="deg", items_type="number", min_items=3, max_items=3),
                ParamSpec("scale", ("number", "array"), "Uniform or per-axis scale."),
                ParamSpec("material", "object", "Optional material override."),
            ),
            tags=("generate", "mesh", "prompt", "ai", "procedural"),
            examples=({"sdk": "scene.generate_mesh('hex ceramic vase', id='vase')"},),
            error_codes=("E_INVALID_ARGUMENT", "E_MODE_UNSUPPORTED", "E_BACKEND_UNAVAILABLE"),
        ),
        OperationSpec(
            name="scene.mesh_op",
            category="modeling",
            summary="Apply a mesh-stage operation (uv_unwrap, edit, sculpt, shape_key, skin_rig, rigid_body, cloth, FX).",
            sdk_method="Scene.mesh_op",
            mcp_tool="assembly",
            mcp_action="mesh_op",
            aliases=("mesh_op", "blender_op", "mesh.op"),
            mutates_scene=True,
            requires_mode="solid",
            params=(
                ParamSpec("op", "string", "Mesh-stage operation type.", required=True, enum=("uv_unwrap", "edit", "sculpt", "shape_key", "skin_rig", "rigid_body", "cloth", "terrain_slab", "foliage", "point_cloud", "beam_sweep", "label")),
                ParamSpec("id", "string", "Target object ID."),
            ),
            additional_properties=True,
            tags=("mesh", "bevel", "subdivide", "smooth", "decimate", "remesh", "solidify", "extrude", "uv", "sculpt", "cloth", "rigid_body", "mesh_op", "blender_op"),
            examples=({"sdk": "scene.mesh_op({'op': 'edit', 'id': 'box', 'kind': 'bevel', 'offset': 0.02, 'segments': 2})"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND", "E_MODE_UNSUPPORTED"),
            since="2.1.0",
        ),
        OperationSpec(
            name="scene.modifier",
            category="modeling",
            summary="Add, update, reorder, enable/disable, or remove a non-destructive modifier on an object.",
            sdk_method="Scene.modifier",
            mcp_tool="assembly",
            mcp_action="modifier",
            aliases=("modifier", "modifier.apply"),
            mutates_scene=True,
            requires_mode="solid",
            params=(
                ParamSpec("id", "string", "Target object ID.", required=True),
                ParamSpec("key", "string", "Unique modifier slot key within the object stack.", required=True),
                ParamSpec("type", "string", "Modifier type (bevel, subdivision, array, mirror, boolean, solidify, decimate, smooth, displace, simple_deform, shrinkwrap, lattice, ...)."),
                ParamSpec("enabled", "boolean", "Whether modifier is active.", has_default=True, default=True),
                ParamSpec("delete", "boolean", "Set true to delete this modifier slot.", has_default=True, default=False),
            ),
            additional_properties=True,
            tags=("modifier", "bevel", "subdivision", "array", "mirror", "boolean", "deform", "twist", "bend", "cable", "stack"),
            examples=({"sdk": "scene.modifier('rod', 'twist1', type='simple_deform', mode='twist', angle=180)"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND", "E_MODE_UNSUPPORTED"),
        ),
        OperationSpec(
            name="scene.shader_nodes",
            category="materials",
            summary="Attach or update a procedural Shader Nodes graph on an object.",
            sdk_method="Scene.shader_nodes",
            mcp_tool="assembly",
            mcp_action="shader_nodes",
            aliases=("shader_nodes", "shader.nodes"),
            mutates_scene=True,
            requires_mode="solid",
            params=(
                ParamSpec("id", "string", "Target object ID.", required=True),
                ParamSpec("graph", ("object", "null"), "Shader node graph definition, or null to remove.", required=True),
            ),
            tags=("shader", "nodes", "material", "procedural", "texture", "pbr"),
            examples=({"sdk": "scene.shader_nodes('floor', {'nodes': {...}, 'output': 'out'})"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND", "E_MODE_UNSUPPORTED"),
        ),
        OperationSpec(
            name="scene.geo_nodes",
            category="modeling",
            summary="Create, update, or delete a declarative Geometry Nodes DAG object.",
            sdk_method="Scene.geo_nodes",
            mcp_tool="assembly",
            mcp_action="geo_nodes",
            aliases=("geo_nodes", "geometry_nodes"),
            mutates_scene=True,
            requires_mode="solid",
            params=(
                ParamSpec("id", "string", "Geometry nodes object ID.", required=True),
                ParamSpec("nodes", "object", "Node definitions keyed by node ID."),
                ParamSpec("output", "string", "Output node ID."),
                ParamSpec("at", "array", "World position [x, y, z].", unit="m", items_type="number", min_items=3, max_items=3),
                ParamSpec("rotate", "array", "Euler XYZ rotation.", unit="deg", items_type="number", min_items=3, max_items=3),
                ParamSpec("scale", ("number", "array"), "Scale factor."),
                ParamSpec("material", "object", "Material definition."),
                ParamSpec("delete", "boolean", "Delete this geo_nodes object.", has_default=True, default=False),
            ),
            additional_properties=True,
            tags=("geo_nodes", "geometry", "procedural", "scatter", "curve", "sweep", "cable", "twisted", "instances"),
            examples=({"sdk": "scene.geo_nodes('cable', nodes={'c': {'type': 'curve_line', ...}}, output='c')"},),
            error_codes=("E_INVALID_ARGUMENT", "E_MODE_UNSUPPORTED"),
        ),
        OperationSpec(
            name="scene.set_material",
            category="materials",
            summary="Assign a PBR material preset or override PBR fields (color, roughness, metallic, transmission, ior, emission, etc.) on an object.",
            sdk_method="Scene.set_material",
            mcp_tool="assembly",
            mcp_action="material",
            aliases=("material", "set_material"),
            mutates_scene=True,
            requires_mode="solid",
            params=(
                ParamSpec("id", "string", "Target object ID.", required=True),
                ParamSpec("preset", "string", "Material preset name (see scene.catalog()['materials'])."),
                ParamSpec("color", "string", "Hex color '#RRGGBB'."),
                ParamSpec("roughness", "number", "Surface roughness 0..1.", minimum=0.0, maximum=1.0),
                ParamSpec("metallic", "number", "Metallic factor 0..1.", minimum=0.0, maximum=1.0),
                ParamSpec("ior", "number", "Index of refraction.", minimum=1.0, maximum=3.0),
                ParamSpec("transmission", "number", "Glass/dielectric transmission 0..1.", minimum=0.0, maximum=1.0),
            ),
            additional_properties=True,
            tags=("material", "pbr", "color", "metal", "glass", "roughness", "preset"),
            examples=({"sdk": "scene.set_material('orb', preset='gold', roughness=0.18)"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND", "E_MODE_UNSUPPORTED"),
        ),
        OperationSpec(
            name="scene.set_lighting",
            category="lighting",
            summary="Apply a studio or environment lighting preset to the scene.",
            sdk_method="Scene.set_lighting",
            mcp_tool="assembly",
            mcp_action="material",
            aliases=("set_lighting", "lighting"),
            mutates_scene=True,
            requires_mode="solid",
            params=(
                ParamSpec("scene_preset", "string", "Lighting preset name (see scene.catalog()['scenes']).", required=True),
            ),
            tags=("lighting", "studio", "sun", "sky", "environment", "preset"),
            examples=({"sdk": "scene.set_lighting('studio')"},),
            error_codes=("E_INVALID_ARGUMENT", "E_MODE_UNSUPPORTED"),
        ),
        OperationSpec(
            name="scene.region",
            category="modeling",
            summary="Apply a local CSG region edit (pocket, boss, slot, hole, fillet) on an object face.",
            sdk_method="Scene.region",
            mcp_tool="assembly",
            mcp_action="region",
            aliases=("region",),
            mutates_scene=True,
            requires_mode="solid",
            params=(
                ParamSpec("id", "string", "Target object ID.", required=True),
                ParamSpec("kind", "string", "Region operation kind.", required=True),
                ParamSpec("side", "string", "Target face side.", enum=("top", "bottom", "left", "right", "front", "back")),
            ),
            additional_properties=True,
            tags=("region", "csg", "cut", "hole", "pocket", "boss", "boolean"),
            examples=({"sdk": "scene.region({'id': 'plate', 'kind': 'hole', 'side': 'top', 'radius': 0.02})"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND", "E_MODE_UNSUPPORTED"),
        ),
        OperationSpec(
            name="scene.animate",
            category="animation",
            summary="Define or update keyframe animations, procedural motion clips, or rig constraints.",
            sdk_method="Scene.animate",
            mcp_tool="assembly",
            mcp_action="animate",
            aliases=("animate",),
            mutates_scene=True,
            requires_mode="solid",
            additional_properties=True,
            tags=("animate", "animation", "keyframes", "clips", "rig", "ik", "motion"),
            examples=({"sdk": "scene.animate({'fps': 24, 'frames': 48, 'objects': {...}})"},),
            error_codes=("E_INVALID_ARGUMENT", "E_MODE_UNSUPPORTED"),
        ),
        OperationSpec(
            name="scene.sculpt",
            category="modeling",
            summary="Apply a sculpting brush stroke to an object mesh with optional symmetry and masking.",
            sdk_method="Scene.sculpt",
            mcp_tool="assembly",
            mcp_action="mesh_op",
            aliases=("sculpt",),
            mutates_scene=True,
            requires_mode="solid",
            params=(
                ParamSpec("id", "string", "Target object ID.", required=True),
                ParamSpec("brush", "string", "Brush name.", required=True, enum=("inflate", "grab", "smooth", "flatten", "pinch", "draw", "clay", "crease", "scrape", "snake_hook")),
                ParamSpec("at", "array", "3D stroke center [x, y, z].", unit="m", items_type="number", min_items=3, max_items=3),
                ParamSpec("radius", "number", "Brush radius.", unit="m", has_default=True, default=0.15, minimum=0.0001),
                ParamSpec("strength", "number", "Brush strength.", has_default=True, default=0.5, minimum=-10.0, maximum=10.0),
                ParamSpec("falloff", "string", "Falloff profile.", has_default=True, default="smooth", enum=("smooth", "linear", "sharp", "constant")),
            ),
            additional_properties=True,
            tags=("sculpt", "brush", "organic", "deform", "inflate", "smooth", "grab"),
            examples=({"sdk": "scene.sculpt('sphere', 'inflate', at=[0, 0, 0.1], radius=0.08, strength=0.3)"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND", "E_MODE_UNSUPPORTED"),
        ),
        OperationSpec(
            name="scene.skin_rig",
            category="rigging",
            summary="Bind a skeletal armature with automatic skin weights, IK, and animation clips to a mesh.",
            sdk_method="Scene.skin_rig",
            mcp_tool="assembly",
            mcp_action="mesh_op",
            aliases=("skin_rig", "rig"),
            mutates_scene=True,
            requires_mode="solid",
            params=(
                ParamSpec("id", "string", "Target object ID.", required=True),
                ParamSpec("preset", "string", "Built-in skeleton preset."),
                ParamSpec("bones", "array", "Custom bone definitions."),
                ParamSpec("frames", "integer", "Frame count.", has_default=True, default=24, minimum=1),
                ParamSpec("fps", "integer", "Frames per second.", has_default=True, default=24, minimum=1, maximum=240),
            ),
            additional_properties=True,
            tags=("rig", "armature", "skeleton", "skin", "bones", "ik", "character"),
            examples=({"sdk": "scene.skin_rig('char', preset='biped', frames=24)"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND", "E_MODE_UNSUPPORTED"),
        ),
        # --- Rendering & Verification ---
        OperationSpec(
            name="scene.faces",
            category="query",
            summary="Select planar faces on an object by cardinal direction and angular tolerance.",
            sdk_method="Scene.faces",
            mcp_tool="assembly",
            mcp_action="faces",
            aliases=("faces",),
            params=(
                ParamSpec("id", "string", "Target object ID.", required=True),
                ParamSpec("side", "string", "Cardinal face normal direction.", required=True, enum=("top", "bottom", "left", "right", "front", "back")),
                ParamSpec("outer", "boolean", "Only select outermost faces.", has_default=True, default=False),
                ParamSpec("degrees", "number", "Angular tolerance.", unit="deg", has_default=True, default=1.0, minimum=0.0, maximum=89.9),
                ParamSpec("expected_count", ("integer", "null"), "Assert exact selected face count.", has_default=True, default=None, minimum=0),
            ),
            tags=("faces", "select", "normal", "side", "geometry"),
            examples=({"sdk": "scene.faces('base', 'top', outer=True)"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND"),
        ),
        OperationSpec(
            name="scene.preview",
            category="rendering",
            summary="Render 4 orthographic preview views (iso, top, front, side) natively.",
            sdk_method="Scene.preview",
            mcp_tool="assembly",
            mcp_action="preview",
            aliases=("preview",),
            tags=("preview", "orthographic", "views", "render"),
            examples=({"sdk": "scene.preview()"},),
            error_codes=("E_NO_PROJECT",),
        ),
        OperationSpec(
            name="scene.render_photo",
            category="rendering",
            summary="Render a physically based path-traced PNG image using the native CPU/Vulkan renderer.",
            sdk_method="Scene.render_photo",
            mcp_tool="assembly",
            mcp_action="render_photo",
            aliases=("render_photo", "render"),
            requires_mode="solid",
            params=(
                ParamSpec("size", "string", "Resolution 'WxH' in pixels.", unit="px", has_default=True, default="800x600"),
                ParamSpec("spp", "integer", "Samples per pixel.", has_default=True, default=32, minimum=1, maximum=4096),
                ParamSpec("camera", ("object", "null"), "Optional camera override {at, look, fov}.", has_default=True, default=None),
                ParamSpec("backend", ("string", "null"), "Compute backend override.", has_default=True, default=None, enum=("cpu", "gpu", "vulkan", "auto", None)),
                ParamSpec("render_v2", ("object", "null"), "CPU: volumes (fluid materials or VDB), hair (saved groom names), bsdf_layers, medium_priority, instance_groups, out_of_core, page_threshold_bytes. GPU: gpu_devices (distinct Vulkan indices), vram_budget_mb.", has_default=True, default=None),
                ParamSpec("transparent", "boolean", "Render transparent background.", has_default=True, default=False),
            ),
            tags=("render", "photo", "path-trace", "image", "png", "camera", "gpu", "vulkan", "cpu"),
            examples=({"sdk": "scene.render_photo(size='800x600', spp=32)"},),
            error_codes=("E_INVALID_ARGUMENT", "E_MODE_UNSUPPORTED", "E_BACKEND_UNAVAILABLE"),
        ),
        OperationSpec(
            name="scene.render_video",
            category="rendering",
            summary="Render an animated scene to GIF or MP4 video.",
            sdk_method="Scene.render_video",
            mcp_tool="assembly",
            mcp_action="render_video",
            aliases=("render_video", "video"),
            params=(
                ParamSpec("format", "string", "Output video format.", has_default=True, default="gif", enum=("gif", "mp4")),
                ParamSpec("frames", "integer", "Number of frames to render.", has_default=True, default=24, minimum=1, maximum=100000),
                ParamSpec("size", "string", "Resolution 'WxH' in pixels.", unit="px", has_default=True, default="480x360"),
                ParamSpec("clip", ("string", "null"), "Optional animation clip name.", has_default=True, default=None),
            ),
            tags=("render", "video", "gif", "mp4", "animation"),
            examples=({"sdk": "scene.render_video(fmt='gif', frames=24)"},),
            error_codes=("E_INVALID_ARGUMENT", "E_BACKEND_UNAVAILABLE"),
        ),
        # --- Transactions, Drafts & Branching (Section 28) ---
        OperationSpec(
            name="scene.transaction",
            category="transaction",
            summary="Open a universal transaction supporting all SDK writes, nested transactions, savepoints, dry-run, undo/redo, partial revert, and atomic validated commit.",
            sdk_method="Scene.transaction",
            mcp_tool="run_code",
            aliases=("transaction", "tx"),
            mutates_scene=True,
            requires_revision=False,
            params=(
                ParamSpec("name", ("string", "null"), "Optional draft name for disk persistence.", has_default=True, default=None),
                ParamSpec("dry_run", "boolean", "If true, validates and solves all operations without committing to disk.", has_default=True, default=False),
                ParamSpec("auto_commit", "boolean", "Automatically commit on clean context-manager exit (ignored when dry_run=True).", has_default=True, default=False),
                ParamSpec("validate_on_commit", "boolean", "Run geometry/scene validation before committing.", has_default=True, default=True),
            ),
            tags=("transaction", "atomic", "savepoint", "nested", "dry-run", "undo", "redo", "draft", "commit", "rollback"),
            examples=({"sdk": "with scene.transaction() as tx:\n    tx.set_params(r=0.3)\n    tx.commit()"},),
            error_codes=("E_TRANSACTION_STATE", "E_SAVEPOINT_NOT_FOUND", "E_VALIDATION_FAILED", "E_STALE_REVISION"),
            since="2.1.0",
        ),
        OperationSpec(
            name="scene.branch",
            category="versioning",
            summary="Create, list, checkout, compare, or merge revision branches with object-level conflict detection.",
            sdk_method="Scene.branch",
            mcp_tool="assembly",
            mcp_action="branch",
            aliases=("branch", "branches", "merge", "checkout"),
            mutates_scene=True,
            params=(
                ParamSpec("name", "string", "Branch name.", required=True, min_length=1, max_length=64),
                ParamSpec("from_rev", ("integer", "null"), "Source revision number (defaults to current head).", has_default=True, default=None, minimum=1),
            ),
            tags=("branch", "merge", "diff", "conflict", "variant", "versioning", "git"),
            examples=({"sdk": "scene.branch('variant_a')\nscene.merge('variant_a', strategy='ours')"},),
            error_codes=("E_BRANCH_NOT_FOUND", "E_BRANCH_EXISTS", "E_MERGE_CONFLICT"),
            since="2.1.0",
        ),
        # --- Async Jobs (06.22 / Section 29 foundation) ---
        OperationSpec(
            name="job.submit",
            category="jobs",
            summary="Submit a long-running scene operation (render_photo, render_video, verify, apply, custom) as an asynchronous tracked job.",
            sdk_method="Scene.jobs.submit",
            mcp_tool="job",
            mcp_action="submit",
            aliases=("jobs.submit",),
            requires_revision=False,
            params=(
                ParamSpec("action", "string", "Assembly action to execute asynchronously.", required=True),
                ParamSpec("data", "object", "Action payload dictionary.", has_default=True, default={}),
                ParamSpec("priority", "integer", "Queue priority (higher runs first).", has_default=True, default=0, minimum=-10, maximum=10),
            ),
            tags=("job", "async", "background", "queue", "progress", "cancel", "pause", "resume", "render_async"),
            examples=({"sdk": "job = scene.jobs.submit('render_photo', {'size': '1280x720', 'spp': 64})"},),
            error_codes=("E_INVALID_ARGUMENT", "E_JOB_NOT_FOUND", "E_JOB_STATE"),
            since="2.1.0",
        ),
        # --- Mesh API (v2.2) & Semantic Selection ---
        OperationSpec(
            name="mesh.edit",
            category="modeling",
            summary="Open an editable BMesh (quads/n-gons, half-edge connectivity, inset, extrude, bevel, loop cut, bisect, bridge, spin, screw, dissolve, attributes, vertex groups) for an object.",
            sdk_method="Scene.edit_mesh",
            mcp_tool="run_code",
            aliases=("edit_mesh", "bmesh", "mesh.bevel", "mesh.extrude", "mesh.inset"),
            mutates_scene=True,
            requires_mode="solid",
            params=(
                ParamSpec("obj_id", "string", "Target object ID to edit.", required=True),
                ParamSpec("commit", "boolean", "Commit edited mesh as a new revision on exit.", has_default=True, default=True),
            ),
            tags=("bmesh", "mesh", "quad", "ngon", "inset", "extrude", "bevel", "loop_cut", "bisect", "knife", "bridge", "dissolve", "poke", "spin", "screw", "slide", "proportional", "seam", "crease", "vertex_groups", "attributes"),
            examples=({"sdk": "with scene.edit_mesh('building') as mesh:\n    windows = mesh.faces.select(normal=[0,-1,0], height=(1.0,3.0)).inset(0.12)\n    windows.extrude(-0.25)\n    windows.material('glass')"},),
            error_codes=("E_OBJECT_NOT_FOUND", "E_VALIDATION_FAILED"),
            since="2.2.0",
        ),
        OperationSpec(
            name="scene.select",
            category="query",
            summary="Semantic, geometric, and spatial selection of objects or mesh faces (orientation, height, area, material, role, tags, facing, exclude_facing).",
            sdk_method="Scene.select",
            mcp_tool="run_code",
            aliases=("select", "semantic_select"),
            params=(
                ParamSpec("type", "string", "Element type to select.", has_default=True, default="object", enum=("object", "face")),
                ParamSpec("object", ("string", "null"), "Object ID when type='face'.", has_default=True, default=None),
            ),
            additional_properties=True,
            tags=("select", "semantic", "spatial", "filter", "facing", "window", "similar", "symmetric", "visible"),
            examples=({"sdk": "scene.select(type='face', object='house', orientation='up', area_gt=2.0)"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND"),
            since="2.2.0",
        ),
        OperationSpec(
            name="scene.evaluate",
            category="scene",
            summary="Evaluate dirty nodes, drivers, and constraints in the Scene Dependency Graph incrementally (optionally in parallel or at arbitrary time/frame).",
            sdk_method="Scene.evaluate",
            mcp_tool="run_code",
            aliases=("evaluate", "depsgraph.evaluate"),
            requires_revision=False,
            params=(
                ParamSpec("time_sec", ("number", "null"), "Evaluation time in seconds.", unit="s", has_default=True, default=None),
                ParamSpec("frame", ("integer", "null"), "Evaluation frame number.", has_default=True, default=None),
                ParamSpec("parallel", "boolean", "Evaluate independent dependency branches in parallel.", has_default=True, default=False),
                ParamSpec("quality", "string", "Modifier evaluation quality profile.", has_default=True, default="final", enum=("preview", "final")),
            ),
            tags=("evaluate", "depsgraph", "dependency", "incremental", "dirty", "parallel", "cache", "scene_data"),
            examples=({"sdk": "scene.evaluate(parallel=True, quality='preview')\nprint(scene.changed_objects())"},),
            error_codes=("E_INVALID_ARGUMENT",),
            since="2.3.0",
        ),
        OperationSpec(
            name="scene.constraints",
            category="scene",
            summary="Attach, configure, or reorder ObjectConstraints (copy_location, track_to, follow_path, limit_*, maintain_distance, floor, shrinkwrap, transformation) with influence blending.",
            sdk_method="Scene.objects",
            mcp_tool="run_code",
            aliases=("constraints", "add_constraint", "track_to"),
            mutates_scene=True,
            requires_revision=False,
            params=(
                ParamSpec("name", "string", "Constraint name.", required=True),
                ParamSpec("constraint_type", "string", "Constraint type.", required=True),
                ParamSpec("target", ("string", "null"), "Target object or curve name.", has_default=True, default=None),
                ParamSpec("influence", "number", "Blending influence 0..1.", has_default=True, default=1.0, minimum=0.0, maximum=1.0),
            ),
            additional_properties=True,
            tags=("constraint", "track_to", "copy_location", "follow_path", "floor", "limit", "shrinkwrap", "rig", "influence"),
            examples=({"sdk": "cam.track_to(car)\nobj.add_constraint('fl', 'floor', floor_z=0.0)"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND"),
            since="2.4.0",
        ),
        OperationSpec(
            name="scene.drivers",
            category="scene",
            summary="Bind safe AST math drivers to object, light, material, or modifier properties referencing cross-object properties, time, distance, or physics state.",
            sdk_method="Scene.add_driver",
            mcp_tool="run_code",
            aliases=("drivers", "add_driver"),
            mutates_scene=True,
            requires_revision=False,
            params=(
                ParamSpec("target_type", "string", "Target data block category.", required=True, enum=("object", "light", "material", "modifier")),
                ParamSpec("target_name", "string", "Target name.", required=True),
                ParamSpec("target_path", "string", "Property path (e.g. 'rotation.x', 'energy', 'roughness', 'twist1.angle').", required=True),
                ParamSpec("expression", "string", "Safe math expression.", required=True),
                ParamSpec("variables", "object", "Driver variable bindings.", has_default=True, default={}),
            ),
            tags=("driver", "expression", "parametric", "math", "time", "distance", "physics", "material", "modifier"),
            examples=({"sdk": "scene.add_driver('light', 'lamp', 'energy', 'max(0, 1 - t) * 500')"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND"),
            since="2.4.0",
        ),
        OperationSpec(
            name="geo_nodes.v2",
            category="modeling",
            summary="Geometry Nodes 2.0 vectorized graph engine with 5 domains, attribute transfer, field math, manifold3d boolean, curves, unmaterialized nested instances (millions), reusable Node Groups, Repeat/Simulation Zones, For Each Element, per-node caching, and intermediate inspection.",
            sdk_method="Scene.geo_graph",
            mcp_tool="run_code",
            aliases=("geo_graph", "gn2", "create_node_group"),
            requires_revision=False,
            params=(
                ParamSpec("name", "string", "Graph name.", has_default=True, default="GeoGraph"),
            ),
            tags=("geometry_nodes", "gn2", "fields", "attributes", "domains", "repeat", "simulation", "for_each", "node_group", "instances", "million", "boolean", "curve", "dual_mesh", "raycast", "proximity"),
            examples=({"sdk": "g = scene.geo_graph('forest')\ng.add_node('pts', 'points_grid', nx=1000, ny=1000)\ng.add_node('tree', 'mesh_cube', size=[0.4, 0.4, 2.0])\ng.add_node('inst', 'instance_on_points', points='@pts', instance='@tree')\nres = g.evaluate('inst')"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND"),
            since="2.5.0",
        ),
        OperationSpec(
            name="curves.create",
            category="modeling",
            summary="Create Bezier, B-Spline, NURBS curves/surfaces, Catmull-Rom splines, import SVG paths, or generate extruded 3D text with sweep, loft, revolve, trim, intersection, and curve deform.",
            sdk_method="Scene.curve_bezier",
            mcp_tool="run_code",
            aliases=("curve_bezier", "curve_nurbs", "import_svg", "text_3d"),
            requires_revision=False,
            tags=("curve", "spline", "bezier", "bspline", "nurbs", "catmull_rom", "sweep", "loft", "revolve", "svg", "text"),
            examples=({"sdk": "c = scene.curve_bezier([[0,0,0],[1,1,0],[2,0,0]])\nbm = c.bevel_profile(0.05)"},),
            error_codes=("E_INVALID_ARGUMENT",),
            since="2.6.0",
        ),
        OperationSpec(
            name="uv.unwrap",
            category="modeling",
            summary="BMesh UV mapping manager: multi-UV channels, seams, ABF/conformal/Smart UV project, island packing, average scale, stretch minimization, pin/unpin, stitch/weld, texel density, UDIM, trimsheets, transfer, and auto_fix.",
            sdk_method="Scene.uv",
            mcp_tool="run_code",
            aliases=("uv", "uv_tools"),
            requires_revision=False,
            tags=("uv", "unwrap", "seam", "island", "pack", "udim", "trimsheet", "texel_density", "stretch", "autofix"),
            examples=({"sdk": "mgr = scene.uv(bm)\nreport = mgr.auto_fix(overlaps=True, max_stretch=0.15, texel_density=512)"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND"),
            since="2.6.0",
        ),
        OperationSpec(
            name="sculpt.v2",
            category="modeling",
            summary="Sculpting & Retopology v2 session: dyntopo, multires, face sets, auto masking, boundary/elastic/pose/cloth/clay_strips/layer/multiplane_scrape/texture/alpha brushes, sculpt layers, curve detail, adaptive & quad remesh, semantic region sculpting.",
            sdk_method="Scene.sculpt_session",
            mcp_tool="run_code",
            aliases=("sculpt_session", "sculpt_v2"),
            requires_revision=False,
            tags=("sculpt", "dyntopo", "multires", "face_sets", "retopology", "quad_remesh", "clay_strips", "cloth", "pose", "layer"),
            examples=({"sdk": "sc = scene.sculpt_session(bm)\nsc.region(bm.faces.select(orientation='up'), operation='inflate', strength=0.12)"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND"),
            since="2.6.0",
        ),
        OperationSpec(
            name="baking.bake",
            category="materials",
            summary="High-poly to low-poly cage-based PBR map baking (normal, ao, curvature, thickness, position, material_id, displacement, emission, lightmap), padding, PBR export, SDK texture painting, projection, decals, and procedural masks.",
            sdk_method="Scene.baker",
            mcp_tool="run_code",
            aliases=("baker", "bake_high_to_low", "texture_paint"),
            requires_revision=False,
            tags=("bake", "normal", "ao", "curvature", "thickness", "lightmap", "cage", "padding", "paint", "decal", "wear", "dirt"),
            examples=({"sdk": "maps = scene.baker().bake_high_to_low(hi_bm, lo_bm, size=64, padding=2)"},),
            error_codes=("E_INVALID_ARGUMENT",),
            since="2.6.0",
        ),
        OperationSpec(
            name="shader.runtime",
            category="materials",
            summary="Runtime ray-hit Shader Nodes evaluator with independent BSDF closures, Mix/Add, procedural textures (Brick, Magic, White Noise, Gabor, Noise, Voronoi, 4D, Env, Sky, UDIM), Shader Node Groups, displacement, bump, parallax, and mip filtering.",
            sdk_method="Scene.runtime_shader",
            mcp_tool="run_code",
            aliases=("runtime_shader", "bsdf"),
            requires_revision=False,
            tags=("shader", "bsdf", "glossy", "glass", "hair", "volume", "brick", "voronoi", "gabor", "displacement", "bump", "parallax"),
            examples=({"sdk": "sh = scene.runtime_shader('metal')\nsh.add_node('g', 'glossy_bsdf', roughness=0.15)\nsh.set_output('g')"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND"),
            since="2.7.0",
        ),
        OperationSpec(
            name="render.pipeline_v2",
            category="rendering",
            summary="Path Tracer v2 transport, scheduling, caching, OpenVDB sparse volumes, curve ray intersection, adaptive sampling, progressive checkpoints, multi-GPU/distributed tiling, multi-sample Cryptomatte, custom AOVs, shadow catcher, and deep buffers.",
            sdk_method="Scene.vdb_grid",
            mcp_tool="run_code",
            aliases=("vdb_grid", "path_tracer_v2"),
            requires_revision=False,
            tags=("render", "pathtracer", "mis", "ies", "portal", "vdb", "volume", "adaptive", "progressive", "multi_gpu", "cryptomatte", "aov", "deep"),
            examples=({"sdk": "vdb = scene.vdb_grid(voxel_size=0.25)\nvdb.set(0, 0, 0, 1.5)"},),
            error_codes=("E_INVALID_ARGUMENT",),
            since="2.7.0",
        ),
        OperationSpec(
            name="animation.v2",
            category="animation",
            summary="Animation Engine v2: arbitrary property F-Curves with cubic Bezier/Auto/Aligned handles, modifiers (noise, cycles, generator, limits), multi-slot Actions, NLA Tracks/Strips (Override/Additive), time remapping, motion paths, subframe evaluation, timeline markers/camera cuts, baking, and lifted limits.",
            sdk_method="Scene.animation",
            mcp_tool="run_code",
            aliases=("animation", "fcurve", "nla", "action", "frame"),
            requires_revision=False,
            tags=("animation", "fcurve", "bezier", "action", "nla", "marker", "camera_cut", "motion_path", "bake", "subframe", "time_remap"),
            examples=({"sdk": "scene.frame(1)\ndoor.rotation.z = 0\ndoor.keyframe('rotation.z')\nscene.frame(48)\ndoor.rotation.z = 100\ndoor.keyframe('rotation.z')\ndoor.fcurve('rotation.z').interpolation = 'BEZIER'"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND"),
            since="2.8.0",
        ),
        OperationSpec(
            name="rigging.v2",
            category="animation",
            summary="Rigging & Character Engine v2: editable Armatures (Edit/Rest Pose), Bone Collections, custom props, Bendy Bones, full Bone Constraints (incl. Spline IK, Stretch To), IK/FK switching, Dual Quaternion Skinning, Heat Diffusion Weighting, WeightMap, Corrective Shape Keys, PSD, Facial Rig, Lip Sync, BVH import/export, Motion Retargeting, Foot Locking, terrain walk, and MotionLibrary.",
            sdk_method="Scene.create_armature",
            mcp_tool="run_code",
            aliases=("rigging", "armature", "bvh", "lip_sync", "facial_rig", "motion_library"),
            requires_revision=False,
            tags=("rigging", "armature", "bone", "ik", "fk", "spline_ik", "stretch_to", "bbone", "dqs", "heat", "skin", "psd", "facial", "lip_sync", "bvh", "retarget", "foot_lock", "motion"),
            examples=({"sdk": "arm = scene.create_armature('hero', preset='biped')\nlib = scene.motion_library()\nlib.apply_clip('walk', arm, 12)"},),
            error_codes=("E_INVALID_ARGUMENT", "E_OBJECT_NOT_FOUND", "E_CYCLE_DETECTED"),
            since="2.8.0",
        ),
        # --- Individual Method Schemas for Uniform MCP Discovery (Fix #7) ---
        OperationSpec(
            name="scene.frame",
            category="animation",
            summary="Get or set the current timeline frame (supports float subframes) and evaluate AnimationSystem.",
            sdk_method="Scene.frame",
            mcp_tool="run_code",
            aliases=("frame",),
            requires_revision=False,
            params=(ParamSpec("frame_number", ("number", "null"), "Frame number (float supported).", has_default=True, default=None),),
            tags=("animation", "frame", "timeline", "subframe"),
            examples=({"sdk": "scene.frame(24.5)"},),
            since="2.8.0",
        ),
        OperationSpec(
            name="scene.create_armature",
            category="animation",
            summary="Create and register an editable Armature in scene.armatures (persisted in SceneDataModel).",
            sdk_method="Scene.create_armature",
            mcp_tool="run_code",
            aliases=("create_armature",),
            mutates_scene=True,
            requires_revision=False,
            params=(
                ParamSpec("name", "string", "Armature name.", has_default=True, default="Armature"),
                ParamSpec("preset", ("string", "null"), "Optional rig preset (biped, quadruped, arm, tentacle).", has_default=True, default=None),
                ParamSpec("size", "number", "Preset scale factor in meters.", unit="m", has_default=True, default=1.0, minimum=0.05),
            ),
            tags=("rigging", "armature", "skeleton", "create"),
            examples=({"sdk": "arm = scene.create_armature('hero', preset='biped')"},),
            since="2.8.0",
        ),
        OperationSpec(
            name="scene.import_bvh",
            category="animation",
            summary="Import a BVH motion capture file or text into (Armature, Action).",
            sdk_method="Scene.import_bvh",
            mcp_tool="run_code",
            aliases=("import_bvh",),
            requires_revision=False,
            params=(
                ParamSpec("source", "string", "Path to .bvh file or raw BVH ASCII text.", required=True),
                ParamSpec("scale", "number", "Unit scale factor.", has_default=True, default=0.01),
            ),
            tags=("bvh", "mocap", "import", "rigging"),
            since="2.8.0",
        ),
        OperationSpec(
            name="scene.motion_library",
            category="animation",
            summary="Open the persistent reusable MotionLibrary for the project.",
            sdk_method="Scene.motion_library",
            mcp_tool="run_code",
            aliases=("motion_library",),
            requires_revision=False,
            tags=("motion", "library", "clips", "walk", "idle"),
            since="2.8.0",
        ),
        OperationSpec(
            name="scene.facial_rig",
            category="animation",
            summary="Create a parametric FacialRig with FACS channels and expression presets.",
            sdk_method="Scene.facial_rig",
            mcp_tool="run_code",
            aliases=("facial_rig",),
            requires_revision=False,
            params=(
                ParamSpec("name", "string", "Rig name.", has_default=True, default="FacialRig"),
                ParamSpec("num_verts", "integer", "Target mesh vertex count.", has_default=True, default=0, minimum=0),
            ),
            tags=("facial", "rig", "expression", "shape_key"),
            since="2.8.0",
        ),
        OperationSpec(
            name="scene.lip_sync",
            category="animation",
            summary="Generate a co-articulated viseme Action from text or timed phoneme list.",
            sdk_method="Scene.lip_sync",
            mcp_tool="run_code",
            aliases=("lip_sync",),
            requires_revision=False,
            params=(
                ParamSpec("text_or_phonemes", ("string", "array"), "Text string or list of [phoneme, start_sec, end_sec].", required=True),
                ParamSpec("duration_sec", ("number", "null"), "Total duration in seconds.", unit="s", has_default=True, default=None),
                ParamSpec("fps", "number", "Frames per second.", has_default=True, default=24.0),
                ParamSpec("action_name", "string", "Output action name.", has_default=True, default="LipSync"),
            ),
            tags=("lip_sync", "viseme", "phoneme", "facial"),
            since="2.8.0",
        ),
        OperationSpec(
            name="scene.publish_data_model",
            category="scene",
            summary="Evaluate SceneDataModel (preserving object TRS animations when present) and publish a GLB revision.",
            sdk_method="Scene.publish_data_model",
            mcp_tool="run_code",
            aliases=("publish_data_model",),
            mutates_scene=True,
            requires_revision=False,
            tags=("publish", "glb", "data_model", "animation", "export"),
            examples=({"sdk": "scene.publish_data_model()"},),
            since="2.3.0",
        ),
        OperationSpec(
            name="scene.edit_mesh",
            category="modeling",
            summary="Open a persistent editable BMesh context for an object with quads/n-gons, attributes, and lineage.",
            sdk_method="Scene.edit_mesh",
            mcp_tool="run_code",
            aliases=("edit_mesh",),
            mutates_scene=True,
            requires_revision=False,
            params=(ParamSpec("obj_id", "string", "Object identifier.", required=True),),
            tags=("bmesh", "mesh", "edit", "topology", "quad", "ngon"),
            examples=({"sdk": "with scene.edit_mesh('box') as bm:\n    bm.subdivide_edges(bm.edges)"},),
            since="2.2.0",
        ),
        OperationSpec(
            name="scene.runtime_shader",
            category="materials",
            summary="Create a RuntimeShaderGraph with independent BSDF closures, procedural textures, and node groups.",
            sdk_method="Scene.runtime_shader",
            mcp_tool="run_code",
            aliases=("runtime_shader",),
            requires_revision=False,
            params=(ParamSpec("name", "string", "Shader name.", has_default=True, default="Shader"),),
            tags=("shader", "bsdf", "material", "runtime"),
            since="2.7.0",
        ),
        OperationSpec(
            name="scene.vdb_grid",
            category="rendering",
            summary="Create a sparse voxel grid prototype (internal JSON format; native OpenVDB pending).",
            sdk_method="Scene.vdb_grid",
            mcp_tool="run_code",
            aliases=("vdb_grid",),
            requires_revision=False,
            params=(
                ParamSpec("origin", "array", "Grid origin [x, y, z].", has_default=True, default=[0.0, 0.0, 0.0]),
                ParamSpec("voxel_size", "number", "Voxel size in meters.", unit="m", has_default=True, default=0.25),
            ),
            tags=("volume", "vdb", "sparse", "grid"),
            since="2.7.0",
        ),
        OperationSpec(
            name="scene.geo_graph",
            category="modeling",
            summary="Create a Geometry Nodes 2.0 vectorized evaluation graph.",
            sdk_method="Scene.geo_graph",
            mcp_tool="run_code",
            aliases=("geo_graph",),
            requires_revision=False,
            params=(ParamSpec("name", "string", "Graph name.", has_default=True, default="GeoGraph"),),
            tags=("geometry_nodes", "gn2", "graph"),
            since="2.5.0",
        ),
        OperationSpec(
            name="scene.curve_bezier",
            category="modeling",
            summary="Create an editable Bezier spline curve.",
            sdk_method="Scene.curve_bezier",
            mcp_tool="run_code",
            aliases=("curve_bezier",),
            requires_revision=False,
            params=(ParamSpec("control_points", "array", "Control points.", required=True),),
            tags=("curve", "bezier", "spline"),
            since="2.6.0",
        ),
        OperationSpec(
            name="scene.curve_nurbs",
            category="modeling",
            summary="Create a rational NURBS curve.",
            sdk_method="Scene.curve_nurbs",
            mcp_tool="run_code",
            aliases=("curve_nurbs",),
            requires_revision=False,
            params=(ParamSpec("control_points", "array", "Control points.", required=True),),
            tags=("curve", "nurbs"),
            since="2.6.0",
        ),
        OperationSpec(
            name="scene.import_svg",
            category="modeling",
            summary="Import SVG paths as editable spline curves.",
            sdk_method="Scene.import_svg",
            mcp_tool="run_code",
            aliases=("import_svg",),
            requires_revision=False,
            params=(ParamSpec("svg_source", "string", "SVG file path or XML string.", required=True),),
            tags=("svg", "import", "curve"),
            since="2.6.0",
        ),
        OperationSpec(
            name="scene.text_3d",
            category="modeling",
            summary="Generate extruded 3D text mesh from string.",
            sdk_method="Scene.text_3d",
            mcp_tool="run_code",
            aliases=("text_3d",),
            requires_revision=False,
            params=(ParamSpec("text", "string", "Text string.", required=True),),
            tags=("text", "extrude", "3d"),
            since="2.6.0",
        ),
        OperationSpec(
            name="scene.uv",
            category="modeling",
            summary="Open a UVManager for a BMesh object.",
            sdk_method="Scene.uv",
            mcp_tool="run_code",
            aliases=("uv",),
            requires_revision=False,
            tags=("uv", "unwrap", "pack"),
            since="2.6.0",
        ),
        OperationSpec(
            name="scene.sculpt_session",
            category="modeling",
            summary="Open a SculptSession v2 for a BMesh object.",
            sdk_method="Scene.sculpt_session",
            mcp_tool="run_code",
            aliases=("sculpt_session",),
            requires_revision=False,
            tags=("sculpt", "retopology", "brush"),
            since="2.6.0",
        ),
        OperationSpec(
            name="scene.baker",
            category="materials",
            summary="Create a TextureBaker for high-to-low cage PBR map baking.",
            sdk_method="Scene.baker",
            mcp_tool="run_code",
            aliases=("baker",),
            requires_revision=False,
            tags=("bake", "normal", "ao", "pbr"),
            since="2.6.0",
        ),
        OperationSpec(
            name="scene.save_data_model",
            category="scene",
            summary="Persist the active editable SceneDataModel to disk under .agent3d/scenes/.",
            sdk_method="Scene.save_data_model",
            mcp_tool="run_code",
            aliases=("save_data_model",),
            mutates_scene=True,
            requires_revision=False,
            tags=("save", "persist", "data_model"),
            since="2.3.0",
        ),
        OperationSpec(
            name="scene.create_scene",
            category="scene",
            summary="Create a new named scene in the project.",
            sdk_method="Scene.create_scene",
            mcp_tool="run_code",
            aliases=("create_scene",),
            mutates_scene=True,
            requires_revision=False,
            params=(ParamSpec("name", "string", "New scene name.", required=True),),
            tags=("scene", "multi_scene", "create"),
            since="2.3.0",
        ),
        OperationSpec(
            name="scene.activate_scene",
            category="scene",
            summary="Switch the active scene context.",
            sdk_method="Scene.activate_scene",
            mcp_tool="run_code",
            aliases=("activate_scene",),
            requires_revision=False,
            params=(ParamSpec("name", "string", "Scene name.", required=True),),
            tags=("scene", "switch", "active"),
            since="2.3.0",
        ),
        OperationSpec(
            name="scene.list_scenes",
            category="scene",
            summary="List all scenes saved in the project.",
            sdk_method="Scene.list_scenes",
            mcp_tool="run_code",
            aliases=("list_scenes",),
            requires_revision=False,
            tags=("scene", "list"),
            since="2.3.0",
        ),
        # --- v2.9 Physics World & Soft Bodies (Sections 19, 20) ---
        OperationSpec(
            name="physics.world",
            category="physics",
            summary="Universal deterministic rigid-body Physics World with compound colliders, convex decomposition, CCD, collision groups, COM, inertia tensor, friction/restitution, sleeping, breakable joints (fixed, hinge, slider, ball_socket, piston, spring, generic_6dof, motor, gear, servo, PID), snapshot/restore, bake/replay, contacts, forces, and revision commit.",
            sdk_method="Scene.physics.create",
            mcp_tool="run_code",
            aliases=("physics", "scene.physics.create"),
            requires_revision=False,
            params=(
                ParamSpec("gravity", "array", "Gravity vector [x, y, z] in m/s^2.", unit="m/s^2", has_default=True, default=[0.0, 0.0, -9.81]),
                ParamSpec("timestep", "number", "Fixed integration timestep in seconds.", unit="s", has_default=True, default=1.0 / 240.0),
            ),
            tags=("physics", "rigid_body", "hinge", "slider", "spring", "motor", "gear", "servo", "pid", "ccd", "bake"),
            examples=({"sdk": "world = scene.physics.create(gravity=[0, 0, -9.81])\nworld.rigid_body('box', mass=10)\nworld.collider('floor')\nworld.simulate(seconds=2)\nworld.bake()"},),
            since="2.9.0",
        ),
        OperationSpec(
            name="scene.physics.soft_body",
            category="physics",
            summary="Create a deformable closed-volume SoftBody with volume-pressure preservation.",
            sdk_method="Scene.physics.soft_body",
            mcp_tool="run_code",
            aliases=("soft_body",),
            requires_revision=False,
            tags=("physics", "soft_body", "deformable", "volume"),
            since="2.9.0",
        ),
        OperationSpec(
            name="scene.physics.cloth",
            category="physics",
            summary="Create an extended ClothSimulation with self-collision, sewing springs, pressure, plasticity, tearing, pin groups, per-region properties, wind & turbulence.",
            sdk_method="Scene.physics.cloth",
            mcp_tool="run_code",
            aliases=("cloth",),
            requires_revision=False,
            tags=("physics", "cloth", "tear", "sewing", "wind", "self_collision"),
            since="2.9.0",
        ),
        OperationSpec(
            name="scene.physics.rope",
            category="physics",
            summary="Create a 1D XPBD RopeSimulation with bending, wind, pinning, and tension readout.",
            sdk_method="Scene.physics.rope",
            mcp_tool="run_code",
            aliases=("rope",),
            requires_revision=False,
            tags=("physics", "rope", "chain"),
            since="2.9.0",
        ),
        OperationSpec(
            name="scene.physics.cable",
            category="physics",
            summary="Create a stiffer CableSimulation with bending resistance and animated colliders.",
            sdk_method="Scene.physics.cable",
            mcp_tool="run_code",
            aliases=("cable",),
            requires_revision=False,
            tags=("physics", "cable", "wire"),
            since="2.9.0",
        ),
        # --- v3.0 Data Exchange, Asset Management & Plugin API (Sections 23, 24, 26) ---
        OperationSpec(
            name="scene.export_file",
            category="io",
            summary="Export the scene or SceneDataModel to any supported format (glb, gltf, obj, fbx, usd, usda, usdc, usdz, abc, ply, svg, bvh, vdb, stl, 3mf, dxf, step, iges, las, laz).",
            sdk_method="Scene.export_file",
            mcp_tool="run_code",
            aliases=("export_file", "export"),
            requires_revision=False,
            params=(
                ParamSpec("path", "string", "Destination file path.", required=True, min_length=1),
                ParamSpec("fmt", ("string", "null"), "Optional explicit format override.", has_default=True, default=None),
            ),
            tags=("export", "io", "gltf", "glb", "obj", "fbx", "usd", "usdz", "alembic", "ply", "svg", "bvh", "vdb", "stl", "3mf", "dxf", "step", "iges", "las", "laz"),
            since="3.0.0",
        ),
        OperationSpec(
            name="scene.import_file",
            category="io",
            summary="Import any supported 3D format into an ExchangeScene and optionally load it into scene.data_model.",
            sdk_method="Scene.import_file",
            mcp_tool="run_code",
            aliases=("import_file",),
            mutates_scene=True,
            requires_revision=False,
            params=(
                ParamSpec("path", "string", "Source file path.", required=True, min_length=1),
                ParamSpec("fmt", ("string", "null"), "Optional explicit format override.", has_default=True, default=None),
                ParamSpec("load_into_model", "boolean", "Merge imported objects into scene.data_model.", has_default=True, default=True),
            ),
            tags=("import", "io", "gltf", "glb", "obj", "fbx", "usd", "usdz", "alembic", "ply", "svg", "bvh", "vdb", "stl", "3mf", "dxf", "step", "iges", "las", "laz"),
            since="3.0.0",
        ),
        OperationSpec(
            name="scene.assets.search",
            category="assets",
            summary="Semantically search indexed and published assets by query, triangle budget, rigged flag, tags, and library.",
            sdk_method="Scene.assets.search",
            mcp_tool="run_code",
            aliases=("assets.search",),
            requires_revision=False,
            params=(
                ParamSpec("query", "string", "Semantic search query.", has_default=True, default=""),
                ParamSpec("max_triangles", ("integer", "null"), "Maximum triangle budget.", has_default=True, default=None),
                ParamSpec("rigged", ("boolean", "null"), "Filter by rigged state.", has_default=True, default=None),
            ),
            tags=("assets", "library", "search", "semantic"),
            since="3.0.0",
        ),
        OperationSpec(
            name="scene.assets.instantiate",
            category="assets",
            summary="Instantiate an asset record or ID into scene.data_model with optional scale/axis/origin normalization.",
            sdk_method="Scene.assets.instantiate",
            mcp_tool="run_code",
            aliases=("assets.instantiate",),
            mutates_scene=True,
            requires_revision=False,
            params=(
                ParamSpec("asset", "string", "Asset ID or name.", required=True, min_length=1),
                ParamSpec("name", ("string", "null"), "Object name in scene.data_model.", has_default=True, default=None),
                ParamSpec("normalize", "boolean", "Normalize units, axis, and origin on import.", has_default=True, default=False),
            ),
            tags=("assets", "instantiate", "import", "normalize"),
            since="3.0.0",
        ),
        OperationSpec(
            name="scene.assets.package_project",
            category="assets",
            summary="Package the project and all referenced internal/external resources into a self-contained ZIP archive with SHA-256 manifest.",
            sdk_method="Scene.assets.package_project",
            mcp_tool="run_code",
            aliases=("assets.package_project",),
            requires_revision=False,
            params=(
                ParamSpec("out_zip_path", "string", "Destination .zip path.", required=True, min_length=1),
            ),
            tags=("assets", "package", "bundle", "zip"),
            since="3.0.0",
        ),
        OperationSpec(
            name="plugins.list",
            category="plugins",
            summary="List registered plugins, extensions, hooks, events, and auto-exposed MCP plugin operations.",
            sdk_method="Scene.plugins",
            mcp_tool="run_code",
            aliases=("plugins", "plugin.list"),
            requires_revision=False,
            tags=("plugins", "extensions", "hooks", "mcp"),
            since="3.0.0",
        ),
        OperationSpec(
            name="scene.streaming", category="scene", sdk_method="Scene.streaming", mcp_tool="run_code",
            summary="Open a spatially indexed large world. Register prototypes and groups, put regions, "
                    "stream camera batches with LOD/HLOD, export views and compile changed GLB tiles.",
            aliases=("streaming",), tags=("world", "streaming", "lod", "hlod", "culling", "instancing", "город"),
            requires_revision=False, returns="WorldStream", transaction_safe=False, since="3.4.0",
            params=(
                ParamSpec("name", "string", "Project world name", has_default=True, default="default"),
                ParamSpec("budget_mb", "number", "Positive geometry and texture cache budget in MiB",
                          has_default=True, default=64),
            ),
            examples=({"sdk": "w = scene.streaming('city')\nresult = w.view(at=[0,0,1], look=[0,1,1])"},),
        ),
        OperationSpec(
            name="scene.fluid", category="effects", sdk_method="Scene.fluid", mcp_tool="run_code",
            summary="Create a FLIP liquid and smoke/fire domain. Emit, step, extract surfaces, cache frames, "
                    "exchange OpenVDB grids and bind density and emission to CPU volume materials.",
            aliases=("fluid",), tags=("fluid", "liquid", "smoke", "fire", "vdb", "foam", "дым", "жидкость"),
            requires_revision=False, returns="Fluid", transaction_safe=False, since="3.3.0",
            params=(
                ParamSpec("name", "string", "Project domain name", has_default=True, default="default"),
                ParamSpec("resolution", ("integer", "array"), "Cell counts, scalar or XYZ, 4..128", minimum=4, maximum=128, items_type="integer", min_items=3, max_items=3, has_default=True, default=32),
                ParamSpec("cell", "number", "Positive voxel size", has_default=True, default=0.05),
                ParamSpec("origin", "array", "Lower XYZ corner", items_type="number", min_items=3, max_items=3, has_default=True, default=[0, 0, 0]),
                ParamSpec("seed", "integer", "Deterministic seed", minimum=0, has_default=True, default=0),
                ParamSpec("load", "boolean", "Open saved snapshot", has_default=True, default=False),
                ParamSpec("frame", ("integer", "null"), "Open cached frame", has_default=True, default=None),
            ),
            examples=({"sdk": "f = scene.fluid('pool')\nf.emit_liquid([.5,.5,.5],[.4,.4,.4])\nresult = f.step(cache=True)"},),
        ),
        *(OperationSpec(
            name=f"scene.{name}", category="effects", summary=description,
            sdk_method=f"Scene.{name}", mcp_tool="run_code", aliases=(name,),
            requires_revision=False, tags=tags, since="3.2.0",
            returns="Hair" if name == "hair" else "Particles", transaction_safe=False,
            params=(
                ParamSpec("name", "string", "Project snapshot name", has_default=True, default="default"),
                ParamSpec("seed", "integer", "Deterministic seed", minimum=0, has_default=True, default=0),
                ParamSpec("load", "boolean", "Reopen saved state", has_default=True, default=False),
            ),
            examples=({"sdk": example},),
        ) for name, description, tags, example in (
            ("hair", "Create strand guides, interpolate roots, groom fur with maps, comb, trim, "
             "simulate dynamics and save for CPU rendering via render_v2.hair.",
             ("hair", "fur", "groom", "feather", "fibers", "шерсть", "волосы"),
             "h = scene.hair('coat', seed=7)\nh.fur('body', 1000).groom(curl=.001)\nresult = h.save()"),
            ("particles", "Emit particles on meshes or in volumes. Step CPU/Vulkan dynamics, "
             "boids, collisions and trails, export GLB instances or save a snapshot.",
             ("particles", "emit", "boids", "vulkan", "частицы"),
             "p = scene.particles('dust')\np.emit(1000, distribution='box')\np.step(wind=[1,0,0])\nresult = p.save()"),
        )),
        # --- v3.1 Compositor & Remote Async Jobs (Sections 15, 29.11-29.15) ---
        OperationSpec(
            name="scene.compositor",
            category="compositor",
            summary="Programmable float32 Compositor Node Graph supporting render layers, alpha over, mix/blend modes, color balance, RGB curves, HSV, exposure, glare, bloom, lens distortion, chromatic aberration, DOF, vector blur, defocus, denoise, cryptomatte, ID mask, dilate/erode, bilateral blur, Z-combine, EXR/PNG output, and frame sequences.",
            sdk_method="Scene.compositor",
            mcp_tool="run_code",
            aliases=("compositor",),
            requires_revision=False,
            tags=("compositor", "post", "glare", "bloom", "dof", "denoise", "cryptomatte", "exr", "sequence"),
            since="3.1.0",
        ),
        OperationSpec(
            name="job.remote_nodes",
            category="jobs",
            summary="List or register remote compute nodes (including Google Colab L4) for asynchronous jobs.",
            sdk_method="Scene.jobs.list_remote_nodes",
            mcp_tool="run_code",
            aliases=("remote_nodes",),
            requires_revision=False,
            tags=("jobs", "remote", "colab", "l4", "gpu", "async"),
            since="3.1.0",
        ),
        # --- Agent Session Drafts ---
        OperationSpec(
            name="session.open",
            category="session",
            summary="Open or resume a persistent named editing session with spatial queries, undo/redo, disk persistence, and resident rendering.",
            sdk_method="Scene.session",
            mcp_tool="agent_session",
            mcp_action="status",
            aliases=("session", "agent_session"),
            requires_revision=True,
            params=(
                ParamSpec("name", "string", "Named draft identifier.", has_default=True, default="default", min_length=1, max_length=64),
                ParamSpec("persistent", "boolean", "Keep session alive across Code Mode calls.", has_default=True, default=True),
            ),
            tags=("session", "draft", "spatial", "raycast", "place", "pick", "inspect", "undo", "redo"),
            examples=({"sdk": "s = scene.session(name='layout')\ns.move('box', delta=[0, 0, 0.2])\ns.commit()"},),
            error_codes=("E_STALE_REVISION", "E_STALE_GENERATION", "E_OBJECT_NOT_FOUND"),
        ),
    ]
    return {op.name: op for op in ops}


OPERATIONS: dict[str, OperationSpec] = _build_registry()

_ALIAS_MAP: dict[str, str] = {}
for _name, _spec in OPERATIONS.items():
    _ALIAS_MAP[_name.lower()] = _name
    for _al in _spec.aliases:
        _ALIAS_MAP[_al.lower()] = _name


def register_operation(spec: OperationSpec) -> OperationSpec:
    """Dynamically register an OperationSpec (used by Plugin API auto-MCP exposure)."""
    OPERATIONS[spec.name] = spec
    _ALIAS_MAP[spec.name.lower()] = spec.name
    for al in spec.aliases:
        _ALIAS_MAP[al.lower()] = spec.name
    return spec


def unregister_operation(name: str) -> bool:
    """Remove a dynamically registered OperationSpec and its aliases."""
    spec = OPERATIONS.pop(name, None)
    if spec is None:
        return False
    _ALIAS_MAP.pop(name.lower(), None)
    for al in spec.aliases:
        if _ALIAS_MAP.get(al.lower()) == name:
            _ALIAS_MAP.pop(al.lower(), None)
    return True


def resolve_operation(name: str) -> OperationSpec:
    if not isinstance(name, str) or not name.strip():
        raise Agent3DError("E_INVALID_ARGUMENT", "Operation name must be a non-empty string")
    key = _ALIAS_MAP.get(name.strip().lower())
    if key is None:
        suggestions = [r["name"] for r in search_operations(name, limit=3)]
        raise Agent3DError(
            "E_UNKNOWN_OPERATION",
            f"Unknown operation: {name!r}",
            hint=f"Did you mean: {', '.join(suggestions)}?" if suggestions else None,
            details={"requested": name, "suggestions": suggestions},
        )
    return OPERATIONS[key]


def list_operations(category: str | None = None) -> list[dict[str, Any]]:
    items = []
    for spec in OPERATIONS.values():
        if category and spec.category != category:
            continue
        items.append(
            {
                "name": spec.name,
                "category": spec.category,
                "summary": spec.summary,
                "sdk_method": spec.sdk_method,
                "mcp_tool": spec.mcp_tool,
                "mcp_action": spec.mcp_action,
                "mutates_scene": spec.mutates_scene,
                "since": spec.since,
            }
        )
    return items


def describe_operation(name: str) -> dict[str, Any]:
    return resolve_operation(name).describe()


def get_schema(name: str | None = None) -> dict[str, Any]:
    if name is None:
        return {
            "api_version": API_VERSION,
            "schema_draft": SCHEMA_DRAFT,
            "operations": {k: v.json_schema() for k, v in OPERATIONS.items()},
        }
    return resolve_operation(name).json_schema()


_SYNONYMS: dict[str, tuple[str, ...]] = {
    "cable": ("geo_nodes", "curve", "sweep", "modifier", "twist"),
    "twisted": ("simple_deform", "modifier", "twist", "geo_nodes"),
    "metal": ("material", "pbr", "metallic", "preset"),
    "wire": ("geo_nodes", "curve", "sweep"),
    "cut": ("region", "boolean", "csg"),
    "hole": ("region", "boolean", "csg"),
    "revert": ("restore", "rollback", "undo", "transaction"),
    "undo": ("rollback", "restore", "transaction", "session"),
    "picture": ("render_photo", "preview", "render"),
    "image": ("render_photo", "preview", "render"),
    "movie": ("render_video", "animate"),
    "background": ("job", "async", "queue"),
    "parallel": ("job", "async", "branch"),
    "variant": ("branch", "merge", "transaction"),
    "save": ("transaction", "draft", "apply"),
    "check": ("verify", "validate_call", "query"),
    "кабель": ("geo_nodes", "curve", "sweep", "modifier"),
    "фаска": ("bevel", "modifier", "mesh_op"),
    "материал": ("material", "pbr", "shader_nodes"),
    "рендер": ("render_photo", "render_video", "preview"),
    "откат": ("rollback", "restore", "transaction"),
    "ветка": ("branch", "merge"),
    "транзакция": ("transaction", "savepoint", "commit"),
}


def search_operations(query: str, limit: int = 8) -> list[dict[str, Any]]:
    if not isinstance(query, str) or not query.strip():
        raise Agent3DError("E_INVALID_ARGUMENT", "Search query must be a non-empty string")
    limit = max(1, min(50, int(limit)))
    raw_tokens = [t for t in re.findall(r"[a-zA-Z0-9_а-яА-ЯёЁ]+", query.lower()) if len(t) > 1]
    expanded: set[str] = set(raw_tokens)
    for tok in raw_tokens:
        for syn in _SYNONYMS.get(tok, ()):
            expanded.add(syn)

    scored: list[tuple[float, OperationSpec]] = []
    for spec in OPERATIONS.values():
        hay_name = f"{spec.name} {' '.join(spec.aliases)} {spec.sdk_method}".lower()
        hay_tags = " ".join(spec.tags).lower()
        hay_desc = f"{spec.summary} {spec.category}".lower()
        score = 0.0
        for tok in raw_tokens:
            if tok in hay_name:
                score += 5.0
            if tok in hay_tags:
                score += 3.5
            if tok in hay_desc:
                score += 2.0
        for tok in expanded - set(raw_tokens):
            if tok in hay_name:
                score += 2.5
            if tok in hay_tags:
                score += 2.0
            if tok in hay_desc:
                score += 1.0
        if score > 0:
            scored.append((score, spec))
    scored.sort(key=lambda item: (-item[0], item[1].name))
    return [
        {
            "name": spec.name,
            "score": round(score, 2),
            "category": spec.category,
            "summary": spec.summary,
            "sdk_method": spec.sdk_method,
            "mcp_tool": spec.mcp_tool,
            "mcp_action": spec.mcp_action,
        }
        for score, spec in scored[:limit]
    ]


def _type_matches(value: Any, expected: str | tuple[str, ...]) -> bool:
    allowed = expected if isinstance(expected, tuple) else (expected,)
    for t in allowed:
        if t == "null" and value is None:
            return True
        if t == "boolean" and isinstance(value, bool):
            return True
        if t == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if t == "string" and isinstance(value, str):
            return True
        if t == "array" and isinstance(value, (list, tuple)):
            return True
        if t == "object" and isinstance(value, dict):
            return True
    return False


def validate_call(
    name: str,
    params: dict[str, Any] | None = None,
    *,
    scene_revision: int | None = None,
    scene_mode: str | None = None,
) -> dict[str, Any]:
    """Validate an operation call without executing or mutating the scene."""
    spec = resolve_operation(name)
    args = {} if params is None else params
    errors: list[dict[str, Any]] = []
    warnings: list[str] = []

    if not isinstance(args, dict):
        errors.append({"field": None, "code": "E_INVALID_ARGUMENT", "message": "params must be a dictionary"})
        return {"valid": False, "operation": spec.name, "errors": errors, "warnings": warnings}

    if spec.requires_revision and scene_revision is not None and scene_revision == 0:
        errors.append({
            "field": None,
            "code": "E_NO_PROJECT",
            "message": f"Operation '{spec.name}' requires an initialized project (revision >= 1).",
        })

    if spec.requires_mode and scene_mode is not None and scene_mode != spec.requires_mode:
        errors.append({
            "field": None,
            "code": "E_MODE_UNSUPPORTED",
            "message": f"Operation '{spec.name}' requires mode='{spec.requires_mode}', got '{scene_mode}'.",
        })

    param_map = {p.name: p for p in spec.params}
    for p in spec.params:
        if p.required and p.name not in args:
            errors.append({"field": p.name, "code": "E_INVALID_ARGUMENT", "message": f"Missing required parameter '{p.name}'."})

    if not spec.additional_properties:
        for key in args:
            if key not in param_map:
                errors.append({"field": key, "code": "E_INVALID_ARGUMENT", "message": f"Unexpected parameter '{key}' for '{spec.name}'."})

    for key, val in args.items():
        p = param_map.get(key)
        if p is None:
            continue
        if not _type_matches(val, p.type):
            errors.append({
                "field": key,
                "code": "E_INVALID_ARGUMENT",
                "message": f"Parameter '{key}' expected type {p.type}, got {type(val).__name__}.",
            })
            continue
        if p.enum is not None and val not in p.enum:
            errors.append({
                "field": key,
                "code": "E_INVALID_ARGUMENT",
                "message": f"Parameter '{key}' must be one of {list(p.enum)}, got {val!r}.",
            })
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            if p.minimum is not None and val < p.minimum:
                errors.append({"field": key, "code": "E_INVALID_ARGUMENT", "message": f"Parameter '{key}'={val} is below minimum {p.minimum}."})
            if p.maximum is not None and val > p.maximum:
                errors.append({"field": key, "code": "E_INVALID_ARGUMENT", "message": f"Parameter '{key}'={val} exceeds maximum {p.maximum}."})
        if isinstance(val, str):
            if p.min_length is not None and len(val) < p.min_length:
                errors.append({"field": key, "code": "E_INVALID_ARGUMENT", "message": f"Parameter '{key}' length must be >= {p.min_length}."})
            if p.max_length is not None and len(val) > p.max_length:
                errors.append({"field": key, "code": "E_INVALID_ARGUMENT", "message": f"Parameter '{key}' length must be <= {p.max_length}."})
        if isinstance(val, (list, tuple)):
            if p.min_items is not None and len(val) < p.min_items:
                errors.append({"field": key, "code": "E_INVALID_ARGUMENT", "message": f"Parameter '{key}' must have at least {p.min_items} items."})
            if p.max_items is not None and len(val) > p.max_items:
                errors.append({"field": key, "code": "E_INVALID_ARGUMENT", "message": f"Parameter '{key}' must have at most {p.max_items} items."})
            if p.items_type is not None:
                for idx, item in enumerate(val):
                    if not _type_matches(item, p.items_type):
                        errors.append({
                            "field": f"{key}[{idx}]",
                            "code": "E_INVALID_ARGUMENT",
                            "message": f"Element {idx} of '{key}' expected {p.items_type}, got {type(item).__name__}.",
                        })

    # Domain-specific check for size="WxH"
    if spec.name in ("scene.render_photo", "scene.render_video") and isinstance(args.get("size"), str):
        if not re.fullmatch(r"\d+x\d+", args["size"]):
            errors.append({"field": "size", "code": "E_INVALID_ARGUMENT", "message": "size must match 'WxH' (e.g. '800x600')."})

    return {
        "valid": len(errors) == 0,
        "operation": spec.name,
        "api_version": API_VERSION,
        "mutates_scene": spec.mutates_scene,
        "errors": errors,
        "warnings": warnings,
    }


def _has_module(mod_name: str) -> bool:
    return importlib.util.find_spec(mod_name) is not None


def get_capabilities() -> dict[str, Any]:
    """Report available compute resources, installed packages, and backend limits."""
    vulkan_ok = False
    vulkan_reason = "not probed"
    try:
        from agent3d.gpu_photo import vulkan_available

        vulkan_ok = bool(vulkan_available())
        vulkan_reason = "available" if vulkan_ok else "no vulkan device or compiler"
    except Exception as exc:
        vulkan_reason = str(exc)

    mem_gb = None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        mem_gb = round((pages * page_size) / (1024**3), 2)
    except Exception:
        pass

    return {
        "api_version": API_VERSION,
        "schema_draft": SCHEMA_DRAFT,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count() or 1,
            "ram_gb": mem_gb,
        },
        "packages": {
            "numpy": _has_module("numpy"),
            "manifold3d": _has_module("manifold3d"),
            "trimesh": _has_module("trimesh"),
            "scipy": _has_module("scipy"),
            "shapely": _has_module("shapely"),
            "embreex": _has_module("embreex"),
            "rtree": _has_module("rtree"),
            "fcl": _has_module("fcl"),
            "OpenEXR": _has_module("OpenEXR"),
            "mujoco": _has_module("mujoco"),
            "xatlas": _has_module("xatlas"),
            "meshoptimizer": _has_module("meshoptimizer"),
        },
        "tools": {
            "g++": shutil.which("g++") is not None,
            "ffmpeg": shutil.which("ffmpeg") is not None,
            "glslangValidator": shutil.which("glslangValidator") is not None,
            "glslc": shutil.which("glslc") is not None,
            "vulkaninfo": shutil.which("vulkaninfo") is not None,
        },
        "backends": {
            "cpu_path_tracer": {
                "available": shutil.which("g++") is not None,
                "supports_denoiser": True,
                "supports_exr": _has_module("OpenEXR"),
                "max_spp_recommended": 512,
                "limits": {"max_resolution": "4096x4096"},
            },
            "vulkan_path_tracer": {
                "available": vulkan_ok,
                "status": vulkan_reason,
                "supports_ray_query": vulkan_ok,
                "max_spp_recommended": 1024,
                "limits": {"max_resolution": "4096x4096"},
            },
            "solid_csg": {
                "available": _has_module("manifold3d"),
                "coordinate_system": "Z-up, metres",
            },
            "geo_nodes": {
                "available": True,
                "limits": {
                    "max_nodes_per_graph": 4096,
                    "max_graphs": 1024,
                    "max_points": 5000000,
                    "max_instances": 10000000,
                    "max_repeat_iterations": 1000,
                },
            },
            "shader_nodes": {
                "available": True,
                "limits": {"max_nodes": 128, "bake_resolution": 1024},
            },
            "code_mode": {
                "available": True,
                "limits": {
                    "max_code_chars": 200000,
                    "inline_stdout_chars": 8000,
                    "overflow_stdout_supported": True,
                },
            },
        },
        "error_codes": sorted(list_error_codes().keys()),
    }


def generate_mcp_schemas() -> dict[str, Any]:
    """Generate MCP tool and action schemas directly from the typed SDK registry."""
    by_tool: dict[str, dict[str, Any]] = {}
    for spec in OPERATIONS.values():
        tool_entry = by_tool.setdefault(
            spec.mcp_tool,
            {"tool": spec.mcp_tool, "api_version": API_VERSION, "actions": {}},
        )
        key = spec.mcp_action or spec.name
        tool_entry["actions"][key] = spec.json_schema()
    return {"api_version": API_VERSION, "tools": by_tool}


def generate_run_code_description() -> str:
    """Build an up-to-date MCP run_code tool description directly from Scene API."""
    sdk_methods = sorted({spec.sdk_method.split(".", 1)[1] for spec in OPERATIONS.values() if spec.sdk_method.startswith("Scene.")})
    return (
        f"Code Mode (API v{API_VERSION}): execute Python (up to 200,000 chars) against pre-bound `scene` (Scene). "
        f"Core methods: {', '.join(f'scene.{m}(...)' for m in sdk_methods)}. "
        "Also supports scene.transaction(dry_run=..., name=...) for atomic multi-step edits, savepoints, undo/redo, "
        "scene.save_draft()/load_draft(), scene.branch()/merge()/diff_revisions(), scene.jobs.submit(...), "
        "scene.session(name=...) for spatial queries & resident rendering, and scene.read_stdout(stdout_id, offset, limit) "
        "for full stdout beyond 8,000 chars. Preloaded: `scene`, `math`, `json`. Assign `result = ...` for structured output."
    )
