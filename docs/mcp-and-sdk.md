# MCP, Code Mode, Python SDK, CLI & HTTP API

Interface reference matching `src/agent3d/server.py`, `src/agent3d/sdk.py`, `src/agent3d/assembly.py`, and `src/agent3d/studio.py`.

## 1. MCP Server (stdio)

Run for a single trusted local project directory:

```bash
agent3d-mcp <project_dir>
# or from source:
.venv/bin/python -m agent3d.server <project_dir>
```

Exposed tools: `assembly`, `run_code`, and `desk` (legacy desk demo).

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

## 4. Studio HTTP API (loopback)

Start: `./start.sh --no-browser --port 0 --workspace <dir> [projects...]`. The server prints its URL on the first line of stdout (`http://127.0.0.1:<port>/`).

- Required `POST` headers: `X-Agent3D: studio`, `Content-Type: application/json`, matching `Host`/`Origin`.
- Key `GET` routes:
  - `/projects` — list of loaded project names.
  - `/api/presets` — material presets, scene lighting presets, curated assets, mesh generators.
  - `/providers` — assistant providers plus `silhouette`.
  - `/api/<project>/history` — revision history (supports `ETag`).
  - `/api/<project>/<N>.glb` — GLB file for revision `N`.
  - `/renders/lodge_compare.html` and allowlisted comparison PNGs (`agent3d`, `optics`, `final`, `caustics`, `v4`, `glass_caustic`).
- Key `POST` routes:
  - `/create` — `{"name": "my_proj"}` (creates a new solid project with a single block).
  - `/api/<project>/edit` — `{"action": "...", "expected": N, "data": {...}}` (body up to 24 MB). Also handles `factory_live` for interactive MuJoCo physics (see [animation-and-physics.md](animation-and-physics.md)).
