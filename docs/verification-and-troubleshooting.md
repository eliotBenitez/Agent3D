# Verification, Diagnostics & Troubleshooting

## 1. Automated Geometry Verification (`glb_tools.py`)

Every write through `assembly` automatically validates the exported `.glb`:
- Welds coincident vertices on a temporary copy with tolerance `1e-7` m.
- Closed meshes: watertightness, consistent face winding, positive volume, and `genus` (if specified).
- Open meshes (`open: true`, e.g. foliage or terrain): non-empty face count (`faces > 0`) and matching material name `m_<id>`.
- World transform check (`origin`, `q`, `scale == [1, 1, 1]`) unless the object is animated, imported, or modified by `blender_ops`.
- `surface_hits`: all triangle-intersecting object pairs (including coplanar contacts). Any pair listed in `avoid` fails the write.

> **Not checked automatically**: complete enclosure without surface intersection, internal self-intersections, structural strength, or exact hole positions beyond total `genus`. Pair `verify` with `faces`, `preview`, and `render_photo`.

## 2. Inspection Actions

- **`query(filters)`**: returns solved `bounds`, `params`, and local recipes.
- **`verify()`**: re-verifies the latest `.glb` via SHA-256 and `glb_tools.py`.
- **`faces(id, side, outer=False, degrees=1.0, expected_count=None)`**: selects faces along world `top`/`bottom`/`front`/`back`/`left`/`right`; returns area, count, and up to 128 face indices.
- **`preview()`**: renders 4 orthographic PNGs (`iso`, `top`, `front`, `side`) into `<project>/views-NNN/` without creating a revision.
- **`diff(data)`**: compares 4 draft views against reference images (`reference` or `references`).
- **Studio Review Viewer**: inspect `.glb` models, compare or roll back revisions (`restore`), verify integrity (`verify`), copy camera poses for AI agents, and trigger `render_photo` / `render_diagnostics` / `render_video` from the current viewport camera. All scene edits go through MCP, Python SDK, or CLI.
- **Cycles comparison (`examples/lodge_compare.py`)**: computes full-frame RGB MAE (0–255) after Lanczos resizing to each reference resolution.

## 3. Common Errors & Fixes

| Error / Symptom | Cause | Fix |
|---|---|---|
| `Stale revision` | `expected` does not match `len(assembly.json)` | Call `query()` / `scene.summary()` and retry with the current revision |
| `Damaged revision` | Manual edit broke an `assembly-NNN.glb` SHA-256 | Never edit saved `.glb` files; use `rollback` or publish a new revision |
| `forbidden surface intersection` | Two objects in `avoid` touch or overlap | Offset by at least `0.0002–0.001` m or adjust `avoid` |
| `Invalid size WxH` | `scene_common.py` requires 3–4 digits per dimension (`\d{3,4}x\d{3,4}`) | Use at least `"160x120"`, not `"64x48"` or `"80x50"` |
| `Топологическую правку edit нужно выполнять до создания shape_key` | Object already has a `shape_key` | Order `blender_ops` with topological `edit` (except `smooth`) **before** `shape_key` |
| `Unknown light kind` | Native path tracer supports `point`, `area`, `sun`, and `spot` | Check light `kind` spelling |
| Over-saturated / dark frame in `agent3d` | Default `tonemap` is `"aces"` | Set `render.tonemap = "agx"` and `render.look = "AgX - Medium High Contrast"` for Cycles parity |
| Missing specular highlight or caustic from a lamp | `visible_glossy: false` or `visible_transmission: false` | Remove the flag or set it to `true` |
| Dark sky or weak mist behind glazing | Unset `volume_bounces` or open glass mesh | Ensure glass is closed with outward normals; set `volume_bounces: 0` for single scattering |
| Missing C++ render dependencies | `g++`, `embree4`, `OpenImageDenoise 2`, or `glm` absent | Install system dev packages; 4-view previews fall back to `embreex` |
| `native_photo.cpp` compile error | Missing `g++` (OpenMP), `glm`, `embree4`, or `OpenImageDenoise 2` | Install system dev packages; binary caches under `$XDG_CACHE_HOME/agent3d` |
| Missing MuJoCo error in `factory_live` | Optional `contacts` extras not installed | Run `uv pip install -e '.[contacts]'` |
| `404` timeout loading a PNG in `lodge_compare.html` | `/renders/` allowlist in `src/agent3d/studio.py` | Add the new file/suffix to the regex in `studio.py` |

## 4. Verification Commands

```bash
# Full unit test suite
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v

# Targeted native photo, optics, caustics & lodge tests
.venv/bin/python -m unittest tests/test_native_photo.py tests/test_optics.py tests/test_caustics.py tests/test_lodge.py -v

# Compare v4 renders against Cycles references
.venv/bin/python examples/lodge_compare.py

# Render a lodge view (fast draft / production still)
.venv/bin/python examples/lodge_photo.py deck /tmp/deck.png --revision 4 --size 800x500 --spp 16
.venv/bin/python examples/lodge_photo.py deck renders/lodge_v4_deck.png --revision 4 --size 1920x1200 --spp 64

# Playwright E2E checks
.venv/bin/python tests/studio_test.py
.venv/bin/python tests/lodge_ui_test.py
.venv/bin/python tests/factory_live_ui_test.py

# LLM benchmark harness
.venv/bin/python tests/benchmark_llm.py --provider mock
.venv/bin/python tests/benchmark_llm.py --provider local
```
