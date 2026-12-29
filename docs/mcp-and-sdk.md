# MCP, Code Mode, Python SDK, CLI & HTTP API

Interface reference matching `src/agent3d/server.py`, `src/agent3d/sdk.py`, `src/agent3d/assembly.py`, and `src/agent3d/studio.py`.

[Большие сцены в SDK и MCP](streaming.md)

[Жидкости, дым и огонь в SDK и MCP](fluids.md)

[Волосы, шерсть и частицы в SDK и MCP](hair-and-particles.md)

## 1. MCP Server (stdio)

Run for a single trusted local project directory:

```bash
agent3d-mcp <project_dir>
# or from source:
.venv/bin/python -m agent3d.server <project_dir>
```

Exposed tools: `assembly`, `run_code`, `agent_session`, `discover`, `job`, and `desk` (legacy desk demo).

### `discover(operation, name=None, query=None, params=None, category=None, limit=8, stdout_id=None, offset=0)`

Self-description and discovery API (API v2.1.0):
- `list`: list registered operations (optionally filtered by `category`).
- `describe`: full typed docs, units, ranges, defaults, examples, compatibility, and schema for `name`.
- `schema`: JSON Schema (Draft 2020-12) for `name` (or all operations if omitted).
- `mcp_schemas`: generated MCP tool/action schemas derived from the typed SDK registry.
- `capabilities`: hardware/compute resources (CPU, RAM, GPU/Vulkan, optional packages) and backend limits.
- `search`: intent/keyword search over SDK & MCP operations.
- `validate_call`: dry-run schema & scene compatibility validation without executing.
- `errors`: full catalog of structured error codes and recovery hints.
- `version`: current API version.
- `read_stdout`: read paginated overflow stdout from `run_code` using `stdout_id`, `offset`, `limit`.

### `job(operation, action=None, data=None, job_id=None, priority=0, timeout=30.0)`

Manage asynchronous background tasks (`submit`, `status`, `progress`, `cancel`, `pause`, `resume`, `result`, `logs`, `list`) with priority queue and persistent logs under `.agent3d/jobs/`.

### `assembly(action, data=None, expected=None)`

| `action` | Kind | `expected` | Key `data` fields | Returns |
|---|---|---|---|---|
| `catalog` | read | no | — | `materials`, `material_presets`, `scenes`, `scene_presets`, `assets`, `mesh_generators`, `import_formats`, `pbr_textures_preserved` |
| `query` | read | no | filters (`id`, `group`, `shape`, `on`, `near`, `radius`) | `revision`, `params`, `objects` |
| `verify` | read | no | — | `revision`, `geometry` (or `contacts` in legacy mode) |
| `faces` | read | no | `id`, `side`, `outer`, `degrees`, `expected_count` | `revision`, area, `count`, up to 128 face indices |
| `preview` | read | no | — | `revision`, `files` (4 PNGs in `views-NNN/`: `iso`, `top`, `front`, `side`) |
| `diff` | read | no | `reference` or `references` (path/base64 per view) | `revision`, discrepancy report across 4 views |
| `render_photo` | read | no | `size` (`"800x600"`), `spp` (`4..256`), `camera`, `photo`, `transparent` | `revision`, `file` (`photo-NNN.png`), `size`, `spp`, `bytes`, `engine` |
| `render_video` | read | no | `format` (`"gif"`/`"mp4"`), `frames`, `size`, `clip` | `revision`, `file` (`anim-NNN.<fmt>`), metadata |
| `apply` | write | **yes** (`0` for new) | full scene document (`mode`, `params`, `objects`, ...) | `revision`, `file`, `sha256`, `changed`, `geometry` |
| `set` | write | **yes** | `{param_name: value, ...}` (declared in `params` only) | `revision`, `file`, `sha256`, `changed`, `geometry` |
| `patch` | write | **yes** | `{obj_id: {fields...} \| null, ...}` (`null` deletes object/import) | `revision`, `file`, `sha256`, `changed`, `geometry` |
| `region` | write | **yes** | `id`, `kind`, `side`, `at`, dimensions (see [scene-spec.md](scene-spec.md)) | `revision`, `file`, `sha256`, `changed`, `geometry` |
| `material` | write | **yes** | `id`, `preset`, `material`/PBR fields, `scene_preset`, `scene` | `revision`, `file`, `sha256`, `changed`, `geometry` |
| `animate` | write | **yes** | animation/rig updates (see [animation-and-physics.md](animation-and-physics.md)) | `revision`, `file`, `sha256`, `changed`, `geometry` |
| `blender_op` | write | **yes** | mesh-stage op (`uv_unwrap`, `edit`, `sculpt`, `shape_key`, `rigid_body`, `cloth`, `terrain_slab`, `foliage`, `point_cloud`) | `revision`, `file`, `sha256`, `changed`, `geometry` |
| `add_asset` | write | **yes** | `asset`, `id`, `at`, `rotate`, `scale`, `material`, `color`, `metallic`, `group` | `revision`, `file`, `sha256`, `changed`, `geometry` |
| `geo_nodes` | write | **yes** | `id`, `nodes`, `output`, `at`, `rotate`, `scale`, `material`, `color`, `metallic`, `group`, `avoid` (or `delete: true`) | `revision`, `file`, `sha256`, `changed`, `geometry` |
| `import_mesh` | write | **yes** | **`path`** (preferred) or `content` (base64) + `filename`, `id`, `at`, `rotate`, `scale`, `material` | `revision`, `file`, `sha256`, `changed`, `geometry` |
| `generate_mesh` | write | **yes** | `prompt`, `provider` (`"auto"`/`"procedural"`/`"http"`), `format`, `id`, `at`, `rotate`, `scale`, `material` | `revision`, `file`, `sha256`, `changed`, `geometry`, `generated_mesh` |
| `rollback` | write | **yes** | — (requires `rev >= 2`; writes a new revision copying `hist[-2]`) | `revision`, `file`, `sha256`, `restored_from` |

> **Token tip**: with `import_mesh`, always pass a local `path` instead of base64 `content`.

### `run_code(code)` (Code Mode)

Runs a short Python snippet (1..16 000 chars) in a single turn against a pre-bound `scene: Scene` object.

- **Preloaded**: `scene`, `math`, `json`.
- **Sandbox restrictions**: `import` and file I/O (`open`) are disabled; only safe builtins are available (`abs`, `all`, `any`, `bool`, `dict`, `enumerate`, `float`, `int`, `isinstance`, `len`, `list`, `max`, `min`, `pow`, `print`, `range`, `round`, `set`, `sorted`, `str`, `sum`, `tuple`, `zip`, `ValueError`, `RuntimeError`, `KeyError`, `TypeError`).
- **Returns**: `{"revision": int, "stdout": str (capped at 8000 chars), "result": JSON | null, "summary": dict}`.
- **Auto-`expected`**: `scene.*` write methods default `expected` to `self.revision` when omitted.

Single-turn `run_code` example:

```python
doc = {
    "mode": "solid",
    "params": {"radius": 0.14},
    "objects": {
        "base": {
            "shape": ["cylinder", "$radius", 0.04],
            "ops": [{"op": "bevel", "edges": "top_rim", "width": 0.004, "segments": 3}],
            "material": {"preset": "walnut"},
        }
    },
}
scene.apply(doc, expected=0)
scene.add_asset("crate_beveled", id="box_a", at=[0.0, 0.0, 0.14], material={"preset": "brass"})
scene.set_lighting("studio")
photo = scene.render_photo(size="800x600", spp=16)
result = {"photo": photo["file"], "rev": scene.revision}
```

### `desk(action, height=None, expected=None)`

Legacy tool for the desk demo (`demos/demo`): `action` ∈ `{"init", "resize", "status", "verify", "rollback"}`. Pass `expected` for `resize` and `rollback`. Uses a separate directory layout (`history.json`, never mixed with `assembly.json`).

---

## 2. Python SDK (`agent3d.sdk.Scene`)

```python
from agent3d.sdk import Scene, run_code_snippet

with Scene("projects/demo", actor="SDK") as scene:
    cat = scene.catalog()
    scene.apply(doc)                      # expected defaults to scene.revision
    scene.set_params(radius=0.18)
    scene.patch({"base": {"color": "#2b6cb0"}})
    scene.add_asset("pedestal_round", id="ped", at=[0, 0, 0.18])
    scene.import_mesh("/abs/path/part.glb", id="part", at=[0, 0, 0.36])
    scene.generate_mesh("hex vase", provider="auto", id="vase", at=[0.3, 0, 0])
    scene.set_material("vase", preset="ceramic", roughness=0.14)
    scene.set_lighting("gallery")
    info = scene.faces("base", "top", outer=True)
    report = scene.verify()
    photo = scene.render_photo(size="1280x800", spp=32)
    result = scene.summary()
```

Full `Scene` API:

- Read: `revision` (property), `catalog()`, `query(filters=None)`, `faces(obj_id, side, outer=False, degrees=1.0, expected_count=None)`, `verify()`, `preview()`, `render_photo(size="800x600", spp=32, camera=None, photo=None, transparent=False)`, `render_video(fmt="gif", frames=24, size="480x360", clip=None)`, `summary()`.
- Write: `apply(doc, expected=None)`, `set_params(expected=None, **params)`, `patch(updates, expected=None)`, `add_asset(asset, id=None, at=None, rotate=None, scale=None, material=None, color=None, metallic=None, group=None, expected=None)`, `import_mesh(path, ...)`, `generate_mesh(prompt, provider="auto", fmt="obj", ...)`, `set_material(obj_id, preset=None, expected=None, **fields)`, `set_lighting(scene_preset, expected=None)`, `region(data, expected=None)`, `animate(data, expected=None)`, `mesh_op(data, expected=None)`, `rollback(expected=None)`.

---

## 3. CLI

```bash
.venv/bin/python -m agent3d.assembly myproj apply examples/flange.json --expected 0
.venv/bin/python -m agent3d.assembly myproj set '{"radius":0.19}' --expected 1
.venv/bin/python -m agent3d.assembly myproj patch '{"flange":{"color":"#3b82f6"}}' --expected 2
.venv/bin/python -m agent3d.assembly myproj faces '{"id":"flange","side":"top","outer":true}'
.venv/bin/python -m agent3d.assembly myproj query '{"group":"main"}'
.venv/bin/python -m agent3d.assembly myproj verify
.venv/bin/python -m agent3d.assembly myproj preview
.venv/bin/python -m agent3d.assembly myproj render_photo '{"size":"800x600","spp":16}'
.venv/bin/python -m agent3d.assembly myproj rollback --expected 3
```

For `apply`, the payload argument is a path to a JSON file. For `diff`, local file paths in `reference` / `references` are automatically read and base64-encoded by the CLI.

---

## 4. Studio HTTP API (Review Viewer, loopback)

Start: `./start.sh --no-browser --port 0 --workspace <dir> [projects...]`. The server prints its URL on the first line of stdout (`http://127.0.0.1:<port>/`).

Studio is a lightweight **Review Viewer**: scene editing happens exclusively through MCP (`agent3d-mcp`), Code Mode SDK (`Scene`), or the CLI.

- Required `POST` headers: `X-Agent3D: studio`, `Content-Type: application/json`, matching `Host`/`Origin`.
- Key `GET` routes:
  - `/projects` — list of loaded project names.
  - `/api/presets` — material presets, scene lighting presets, curated assets, mesh generators.
  - `/api/<project>/history` — revision history (supports `ETag`).
  - `/api/<project>/<N>.glb` — GLB file for revision `N`.
  - `/media/<token>.(png|gif|mp4)` — generated photo/diagnostic/video outputs.
  - `/renders/lodge_compare.html` and allowlisted comparison PNGs (`agent3d`, `optics`, `final`, `caustics`, `v4`, `glass_caustic`).
- Key `POST` route:
  - `/api/<project>/edit` — `{"action": "...", "expected": N, "data": {...}}` (body up to 24 MB). Allowed actions are review, rendering, and showcase only: `verify`, `restore`, `validate_scene`, `render_photo`, `render_diagnostics`, `render_video`, `cancel_op`, `set_weather`, and `factory_live` (see [animation-and-physics.md](animation-and-physics.md)). Scene-mutating actions (`apply`, `patch`, `plan`, etc.) are rejected with HTTP 400.

## Native transport and memory controls

Pass `render_v2` to `Scene.render_photo` or in MCP `assembly` → `render_photo` → `data`. Options apply to the requested still. Object names below refer to existing GLB mesh nodes, with or without the `p_` prefix.

```python
result = scene.render_photo(
    backend="cpu", size="800x600", spp=64,
    render_v2={
        "bsdf_layers": {"panel": [
            {"type": "coat", "coverage": 1, "ior": 1.48, "roughness": 0.06},
            {"type": "surface", "coverage": 0.3, "color": [0.8, 0.2, 0.05],
             "metallic": 0.8, "roughness": 0.25},
        ]},
        "medium_priority": {"glass": 10, "water": 5},
        "instance_groups": [["panel", "glass", "water"]],
        "out_of_core": True,
        "page_threshold_bytes": 1048576,
    },
)
```

- **BSDF**. The C++ integrator samples an ordered list from outside in. Each surface intercepts its coverage of the remaining paths. A coat multiplies coverage by dielectric Fresnel and samples a tinted reflective lobe. The original textured material receives the remainder. RGB is linear. Coverage, roughness, metallic and RGB are in [0, 1], IOR in [1, 10]. The stack supports arbitrary length with these two layer models. It approximates thin coatings and does not simulate internal inter-layer scattering.
- **Media**. Use closed glass meshes with consistent winding. Higher signed integer priority wins, with the most recent entry winning ties. Default priority is zero. Lower-priority boundaries inside the dominant medium update membership without refracting the ray. Reflection preserves membership.
- **Embree**. Instances share prototype geometry. Alpha-masked instances use independent filtered BLASes. Each primitive can belong to one group. An Embree build with `EMBREE_MAX_INSTANCE_LEVEL_COUNT=2` or higher enables an extra level for groups. The single-level fallback preserves composed world transforms. Check `instance_levels` in the single-worker result. Compile and run against matching Embree headers and libraries.
- **Paging**. On Linux, texture, HDR, vertex, normal, UV and index arrays at or above the threshold use file-backed mappings. The OS manages page residency. Temporary storage must have room for the packed scene and mapped arrays. The packed file and unlinked array files use the Agent3D user cache under `paging/`. Set `XDG_CACHE_HOME` to a disk-backed filesystem for scenes larger than RAM. Embree trees, frame buffers and individual texture decoding still need memory. The threshold is per allocation, not a process memory cap.

### Vulkan

```json
{
  "action": "render_photo",
  "data": {
    "backend": "gpu",
    "size": "1280x720",
    "spp": 32,
    "render_v2": {"gpu_devices": [0, 1], "vram_budget_mb": 2048}
  }
}
```

Use one Vulkan enumeration index per physical adapter. Omit `gpu_devices` for automatic single-device selection. With multiple indices, independent native processes trace horizontal strips concurrently. They overlap by up to 32 rows for postprocessing. Only the core rows are published. Each GPU needs its own scene copy. The result includes `gpu_tiles` with indices, UUIDs and core rectangles. Missing or duplicate device UUIDs abort publication. Physical multi-GPU image quality and speed still require a two-adapter test.

The optional MiB budget applies to managed scene buffers per process. Vulkan checks heap pressure via `VK_EXT_memory_budget` when available and uses a capacity-based fallback. At descriptor update boundaries, cold host-mappable buffers can move to a separate host heap. `evicted_bytes` reports migrations. On unified heaps there is no separate target. Ray-query acceleration structures, working buffers and postprocessing can exceed this budget. The fast preview shares the allocator and accepts `AGENT3D_VRAM_MB` through the process environment.
