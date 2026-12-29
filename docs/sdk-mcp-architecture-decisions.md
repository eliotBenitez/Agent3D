# Agent3D SDK & MCP Architecture Decisions

## ADR-001: Single Source of Truth for SDK & MCP Self-Description (`api_registry.py`)

- **Problem**: SDK methods (`sdk.py`), MCP tools (`server.py`), CLI (`assembly.py`), and `Session` (`session.py`) drifted apart in naming, docstrings, parameter descriptions, and capabilities. AI agents had no way to inspect JSON schemas, units, valid ranges, backend limits, or validate calls without executing them.
- **Options Considered**:
  1. Hand-written JSON files separate from Python code (prone to drift).
  2. Pure runtime `inspect.signature` reflection only (lacks units, ranges, examples, semantic tags, backend limits).
  3. Typed metadata registry (`api_registry.py`) combining Python type/signature introspection with structured `OperationSpec` metadata (units, ranges, defaults, examples, compatibility, error codes) and generating JSON Schemas + MCP tool descriptions dynamically.
- **Decision**: Option 3 — `src/agent3d/api_registry.py` as the canonical registry, automatically deriving JSON Schema Draft 2020-12 objects, SDK `help()`/`schema()`/`search()`/`validate_call()`/`capabilities()`, and MCP `discover` tool responses.
- **Consequences**: All new operations in 2.1–3.4 register once and immediately become discoverable, validatable, and self-documented in both SDK and MCP.
- **Compatibility**: Fully backwards compatible; `catalog()` remains intact and is enriched with API version metadata.

## ADR-002: Structured Error Model (`errors.py`)

- **Problem**: All errors were plain `ValueError` or `RuntimeError` strings; agents could not distinguish stale revision conflicts from schema errors, missing objects, or backend unavailability.
- **Decision**: Introduce `Agent3DError(ValueError)` (subclassing `ValueError` for 100% backwards compatibility with existing `assertRaises(ValueError)` tests and `ToolError` handlers!) carrying `code`, `message`, `hint`, `details`, and `to_dict()` / `to_json()`.
- **Consequences**: Existing callers catching `ValueError` keep working unchanged, while agents and MCP callers receive structured error payloads with stable error codes and actionable recovery hints.

## ADR-003: Universal Transactions, Persistent Drafts & Revision Branching (`transactions.py`)

- **Problem**: `Scene` writes committed immediately on every call, while `Session` drafts only supported a subset of edits in memory and were lost on MCP restart. There was no nested transaction, savepoint, dry run, draft undo/redo, partial operation revert, or branching/merging.
- **Decision**:
  - Implement `Transaction` operating on an in-memory document + operation log (`op_id`, `action`, `data`, `before_doc`, `after_doc`), supporting all SDK write operations (`apply`, `set_params`, `patch`, `add_asset`, `import_mesh`, `generate_mesh`, `set_material`, `set_lighting`, `region`, `animate`, `mesh_op`, `sculpt`, `skin_rig`, `modifier`, `shader_nodes`, `geo_nodes`, `annotate`, `move`, `move_light`, `camera`).
  - Support nested transactions (via savepoint stack), named savepoints, `dry_run=True` (validates and solves without committing), `undo()`/`redo()`, `revert_operation(op_id)` (replays remaining operations cleanly on base doc), and `validate()` + atomic `commit(validate=True)` via `execute_scene(..., "session", ...)`.
  - Persist drafts atomically under `<project>/.agent3d/drafts/<name>.json` so they survive MCP server restarts and can be resumed via `scene.load_draft(name)` or `scene.session(name=...)`.
  - Store revision branches under `<project>/.agent3d/branches.json` referencing immutable `assembly.json` revisions (zero breakage to existing `assembly.json` format), with 3-way object-level diff/merge (`ours`, `theirs`, `fail`) and structured conflict reporting.
- **Compatibility**: `assembly.json` remains 100% backwards compatible with Studio and all existing tests.

## ADR-004: `mesh_op` Transition with `blender_op` Alias

- **Problem**: Action name `"blender_op"` contradicts the zero-Blender architecture, yet existing tests and docs use it.
- **Decision**: Make `"mesh_op"` the primary action name in `assembly.py`, `server.py`, `sdk.py`, and `api_registry.py`, while keeping `"blender_op"` as a supported backwards-compatible alias (and supporting both `"mesh_ops"` and `"blender_ops"` where appropriate, storing canonically without breaking existing `assembly.json` specs).

## ADR-005: Long Code Mode Scripts & Paginated `stdout`

- **Problem**: `run_code` capped code at 16,000 chars and silently truncated `stdout` at 8,000 chars.
- **Decision**:
  - Increase default `max_code_chars` to 200,000 chars and support `code_chunks` / script staging (`save_script` / `run_script`) for arbitrarily large programs.
  - Always return `stdout` (capped cleanly for LLM context efficiency, default 8,000 chars), plus `stdout_total_chars`, `stdout_truncated`, and when truncated, save full output to `<project>/.agent3d/stdout/<id>.txt` with `stdout_id` and `scene.read_stdout(stdout_id, offset, limit)` / MCP `discover` or `run_code` access.

## ADR-006: Native BMesh Kernel & Editable Topology Persistence (`bmesh.py`)

- **Problem**: Previously, procedural solids were compiled straight into triangulated GLB meshes, destroying quad/n-gon topology, custom attributes, edge crease/sharp/seam flags, and element identities between edits.
- **Decision**: Implement `src/agent3d/bmesh.py` with explicit `BMVert`, `BMEdge`, `BMFace`, `BMLoop` (with face-cycle `next`/`prev` and radial-cycle `radial_next`/`radial_prev` half-edge links), stable UIDs with lineage map, `VertexGroupStore`, and `AttributeStore`. Persist editable BMesh JSON under `<project>/.agent3d/bmeshes/<id>.json` and triangulate via ear-clipping *only* when exporting GLB.
- **Consequences**: Consecutive `with scene.edit_mesh(id) as mesh:` calls retain exact quads/n-gons, UVs, per-face materials, attributes, and lineage for topology-resilient selection recovery (`selection.py`).

## ADR-007: Animation v2 & Rigging v2 Coexistence with Legacy GLB Pipeline (`animation_v2.py`, `rigging_v2.py`)

- **Problem**: Legacy `animate.py`, `animate_native.py`, and `rigging.py` targeted simple keyframe dicts and fixed glTF skinning with low hardcoded caps (480 frames, 12 clips, 64 bones). Full Blender-grade animation requires F-Curves with cubic Bézier handles, multi-slot Actions, NLA blending, editable Armatures, Dual Quaternion Skinning, Heat Diffusion weighting, BVH, PSD, Facial Rig, and Lip Sync.
- **Decision**: Add `src/agent3d/animation_v2.py` and `src/agent3d/rigging_v2.py` as clean modular engines integrated into `SceneDataModel` (lazy `self._animation`) and `Scene` (`scene.frame()`, `scene.animation`, `scene.create_armature()`, etc.), reusing math/IK primitives from `rigging.py` while lifting hardcoded frame/clip/bone limits in legacy validators (`100_000` frames, `10_000` clips, `512` bones).
- **Consequences**: Zero regressions on existing glTF/rigging workflows (`test_rigging.py` passes untouched), exact support for the checklist DSL (`door.fcurve("rotation.z").interpolation = "BEZIER"`), and clean serialization inside `SceneDataModel.to_dict()`.

## 3.2.0 — Hair and particle state

- SDK handles are available through MCP Code Mode. Explicit saves replace a named NPZ snapshot atomically and preserve the random generator state. Assembly rollback does not revert these files.
- Emitters sample triangle area from a committed GLB mesh, an evaluated object or supplied triangle arrays. Hair and particle trails share the same packed curve transport. Embree uses tapered segments and a Kajiya–Kay response. Hair currently requires the CPU renderer.
- The particle compute kernel shares Vulkan initialization with the renderer. Each step transfers particle buffers to a separate process. CPU code computes neighborhood forces and seeded noise and handles lifecycle events. The GPU integrates motion and resolves floor collisions. The parity test validates a single large step, without claiming sustained animation throughput.

## 3.3.0 — CPU fluid domains

- Liquid markers carry volume and velocity. Trilinear transfers target staggered grid faces. A masked pressure iteration handles the free surface. A cosine transform solves the fully filled closed domain. PIC advects positions and the FLIP blend updates velocities.
- Gas uses semi-Lagrangian advection with a separate projected velocity field. Combustion consumes fuel above an ignition threshold. Heat and smoke generation use a simplified relative model. Liquid and gas have no two-way coupling.
- NPZ snapshots use the same atomic storage as particles and hair. Frame caches include velocities, fuel, marker lifetimes and random state. A material references a domain name and frame. The native CPU path reads paired density and emission arrays in X-fastest order.
- OpenVDB exchange supports one aligned scalar FloatGrid per file. The native bridge expands pruned active tiles and rejects transforms that cannot be represented by its uniform voxel size and origin.

## 3.4.0 — Large worlds

- The streaming API stores immutable prototypes and groups separately from region placements. SQLite WAL snapshots allow an active reader to finish while another handle replaces a region. A revision remains after deletion to reject stale edits.
- Recursive median splits bound each placement page to 4,096 rows. An R-tree selects candidate bounds. Camera-relative double precision coordinates are used for plane and solid-box tests. HLOD may substitute a single page box before placement reads.
- A per-handle LRU accounts for geometry and encoded texture bytes. The iterator permits consumers to release each batch as it arrives. Retaining arrays outside the iterator and building a GLB both require additional memory.
- Exports use shared mesh accessors and EXT_mesh_gpu_instancing. Each region revision gets a local origin and a separate GLB. The compiler atomically publishes an index after completing missing tiles, preserving the previous files for active readers.
