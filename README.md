<div align="center">

# Agent3D Studio

**Transactional, verified 3D studio, native CPU path tracer, and MCP engine for AI agents.**<br/>
Powered by Python 3.12+, `manifold3d`, WebGL 2, Embree 4 + OIDN 2 / Vulkan, and MuJoCo — zero Blender, zero Bob dependency.

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-2E7D32?style=flat-square)](LICENSE)
[![Format: glTF 2.0](https://img.shields.io/badge/Format-glTF%202.0%20(.glb)-4A5568?style=flat-square)](#structure)
[![Protocol: MCP + Code Mode](https://img.shields.io/badge/Protocol-MCP%20%2B%20Code%20Mode-6B46C1?style=flat-square)](#code-mode)
[![Path Tracer: Embree 4 + OIDN 2](https://img.shields.io/badge/Path%20Tracer-Embree%204%20%2B%20OIDN%202-0D9488?style=flat-square)](#showcases)

**English** · [Русский](README.ru.md) · [简体中文](README.zh-CN.md) · [Español](README.es.md)

[Quick Start](#quick-start) · [Showcases](#showcases) · [Code Mode & MCP](#code-mode) · [Capabilities](#capabilities) · [Structure](#structure) · [Documentation](#documentation) · [Verification](#verification)

<br/>

<img src="renders/lodge_v4_lake.png" alt="Lakeside Lodge rendered in Agent3D Studio with the native CPU path tracer" width="100%" />

*Lakeside Lodge (`707,416` triangles) rendered by the native C++ CPU path tracer (`AgX`, HDRI, Snell/Fresnel glass, mist, `64 spp` — **5.43** RGB MAE vs. Cycles).*

</div>

## Highlights

Use [modifier stacks, Shader Nodes and shared CPU/Vulkan rendering](docs/modeling.md) with `uv pip install -e '.[modeling]'`. Try the [material lab](examples/material_lab.py).

Install the optional [agent sessions](docs/agent-sessions.md) with `uv pip install -e '.[agents]'`. Named MCP drafts support spatial queries, resident CPU and Vulkan workers, local rerenders, visual diagnostics and single-revision commits.

| Area | What Agent3D Studio Provides |
|---|---|
| **Transactional glTF 2.0 revisions** | Canonical `.glb` revision history with SHA-256 checksums, optimistic `expected` locking, automated geometry/topology checks, file locking, and instant rollback. |
| **AI-native interfaces** | MCP stdio server (`assembly`, `run_code`, `desk`), Code Mode Python SDK (`Scene`), CLI, and loopback Studio HTTP API. |
| **Zero Blender dependency** | Parametric CSG (`mode=solid`), procedural studio assets, mesh imports, UV/Edit/Sculpt/Shape Keys, Geometry Nodes, sculpting, rigging, and animation compiled purely in Python + `manifold3d` and native C++/Vulkan renderers. |
| **Native CPU & Vulkan GPU path tracers** | Optional C++ CPU renderer (`render.engine = "agent3d"`, Embree 4 + OIDN 2: `AgX`, HDRI, glass, mist, caustics) and cross-platform Vulkan 1.1+ Compute GPU renderer (`render.engine = "agent3d_gpu"`). |
| **Geometry Nodes, Sculpting & Skinning** | Pure-Python JSON DAG (`geo_nodes`: 21 node types, 6 fields), 10-brush sculpting (`symmetry`, `mask`, conforming `detail_size`), and glTF 2.0 `skins` (`JOINTS_0`, `WEIGHTS_0`, 2-bone pole IK, FABRIK, constraints) — zero Blender/Bob required. |
| **Live MuJoCo robotics physics** | Real-time 576 Hz servo-driven contact simulation in Studio with obstacle stall testing, resistance/friction/gravity sliders, and preset scenarios. |
| **Interactive WebGL 2 Studio** | Local browser viewer (`http://127.0.0.1:8796/`) with Three.js PBR shading, camera presets, split-screen render comparison, and GLB/GIF/MP4 export. |

---

<a id="quick-start"></a>
## Quick Start

```sh
# 1. Create environment and install dependencies
uv venv --python 3.12 .venv
uv pip install -r requirements-dev.txt

# 2. Launch Studio (opens http://127.0.0.1:8796/)
./start.sh               # Linux / macOS
# .\start.ps1            # Windows (PowerShell)
# uv run agent3d-studio  # Any OS after `uv pip install -e .`
# Or start headless without opening a browser:
./start.sh --no-browser
```

Open a bundled demo project directly:

```sh
./start.sh demos/lodge
./start.sh demos/valley
./start.sh demos/factory
```

**Optional extras & system tools**

- **Live MuJoCo physics** (for the Robot Factory live mode): `uv pip install -e '.[contacts]'`
- **Native CPU path tracer** (`render.engine = "agent3d"`): auto-compiles `src/agent3d/native_photo.cpp` on first use into the per-user cache (`$XDG_CACHE_HOME/agent3d` / `~/.cache/agent3d` on Linux, `~/Library/Caches/agent3d` on macOS, `%LOCALAPPDATA%\agent3d\cache` on Windows).
  - Linux: `g++`/`clang++` with OpenMP, `glm`, `embree4`, and `OpenImageDenoise 2`.
  - macOS: `brew install libomp glm embree open-image-denoise`.
  - Windows: MSVC (`cl.exe`) or MSYS2/MinGW (`clang++`/`g++`), `glm`, `embree4`, and `OpenImageDenoise 2` (set `EMBREE_DIR` / `OIDN_DIR` if needed).
  - Custom compiler/flags: `CXX`, `AGENT3D_CXXFLAGS`, `AGENT3D_LDFLAGS`.
- **MP4 video export**: requires `ffmpeg`.

---

<a id="showcases"></a>
## Featured Showcases

### Geometry Nodes, Sculpting & Vulkan GPU Path Tracer

Built and rendered with zero Blender and zero Bob dependency:

- **Geometry Nodes** ([examples/geo_nodes_garden.json](examples/geo_nodes_garden.json)): 21 node types (primitives, Bezier/Catmull-Rom sweeps, modifiers, Poisson scattering & instancing) and 6 procedural fields with `$param` bindings.
- **Upgraded Sculpting** ([examples/sculpted_bust.json](examples/sculpted_bust.json)): 10 brushes (`inflate`, `grab`, `smooth`, `flatten`, `pinch`, `draw`, `clay`, `crease`, `scrape`, `snake_hook`), X/Y/Z symmetry, vertex masks, stroke spacing, and conforming local subdivision (`detail_size`).
- **glTF 2.0 Skinning & Rigging** ([examples/rigged_arm.json](examples/rigged_arm.json)): native `skins`, `JOINTS_0`/`WEIGHTS_0`, `inverseBindMatrices`, capsule/rigid auto-weights, analytical 2-bone pole IK, FABRIK, and bone constraints.
- **Vulkan rendering** uses `agent3d_gpu` to trace paths and evaluate materials, lighting and diagnostic passes on the GPU. Vulkan ray queries accelerate traversal on supported hardware. Bloom and display transforms run on Vulkan. SVGF reprojects history across resident previews and filters diffuse and specular light separately on Vulkan. Set `AGENT3D_DENOISER=oidn` for the OIDN path. See [requirements](docs/modeling.md).

---

### Lakeside Lodge & Native CPU Path Tracer

<table>
  <tr>
    <td width="50%"><img src="renders/lodge_v4_deck.png" alt="Lakeside Lodge terrace view, 64 spp" width="100%" /><br/><sub><b>Terrace view</b> · 64 spp · 4.98 MAE vs. Cycles</sub></td>
    <td width="50%"><img src="renders/lodge_v4_dock.png" alt="Lakeside Lodge dock view, 64 spp" width="100%" /><br/><sub><b>Dock view</b> · 64 spp · 5.19 MAE vs. Cycles</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="renders/lodge_studio.png" alt="Lakeside Lodge in WebGL 2 Studio" width="100%" /><br/><sub><b>Interactive WebGL 2 Studio</b> · live lake reflection &amp; presets</sub></td>
    <td width="50%"><img src="renders/glass_caustic.png" alt="Glass sphere caustic rendered with photon mapping" width="100%" /><br/><sub><b>Photon-mapped caustic</b> · single point light through glass</sub></td>
  </tr>
</table>

Run `./start.sh demos/lodge`. Three bottom buttons switch between the wide shot and detail views, and the lake surface reflects the lodge and forest dynamically as you orbit. The scene holds **707,416 triangles** grouped into **21 materials** with **28 embedded textures** (up to 2048 × 2048) for color, normals, occlusion, roughness, and foliage alpha masks. Editing a group moves all of its elements together. Studio uses a local panorama, dynamic shadows, fog, and a planar mirror camera — viewing requires no network, Blender, or MuJoCo. When moving an editable copy, keep `assets/` together with the GLB files and revision history.

> [!NOTE]
> Heavy binary files (`demos/lodge/*.glb`, `demos/lodge/assets/`, and `renders/*.mp4`) are excluded from Git. In a fresh clone, rebuild the lodge scene locally with:
> ```sh
> .venv/bin/python examples/lodge.py demos/lodge .runtime/lodge --fetch
> ```

**Cycles parity (RGB MAE, 0–255 scale)** — measured by [examples/lodge_compare.py](examples/lodge_compare.py) after Lanczos-resizing each Agent3D frame to the saved Cycles reference resolution (lower is closer; sensitive to exposure):

| View | Cycles Reference | v1 | v2 | v3 | v3 + caustics | v4 |
|---|---:|---:|---:|---:|---:|---:|
| Lake | 1920 × 1200 | 14.10 | 15.57 | 13.20 | 13.20 | **5.43** |
| Terrace | 1440 × 900 | 15.73 | 11.92 | 13.89 | 13.83 | **4.98** |
| Dock | 1280 × 800 | 18.16 | 17.10 | 11.79 | 11.85 | **5.19** |

[Interactive Cycles comparison](renders/lodge_compare.html) · [3-view comparison sheet](renders/lodge_v4_comparison.png) · [Studio comparison UI](renders/lodge_comparison_preview.png) · [Previous Bob render](renders/lodge_bob_before.png) · [Cycles reference](renders/lodge.png) · Locally generated GLB: `demos/lodge/assembly-004.glb`

<details>
<summary><b>Path tracer architecture, full v1–v4 render matrix &amp; rebuild commands</b></summary>

<br/>

Select any angle in Studio and click **Photo** to render the current view at `1920 × 1200` and `48 spp`. The linked v4 PNGs were rendered at `64 spp`. The [updated terrace render](renders/lodge_interior_deck.png) uses the same scene and exposure with spherical lamp sampling, linear texture filtering, Blackman–Harris pixel filtering and the [OpenColorIO AgX display transform](docs/materials-lighting-render.md).

- **Alpha-masked foliage.** With `render.engine = "agent3d"`, the renderer reads GLB files directly. For `MASK` materials, texture alpha is multiplied by base color opacity and tested against `alphaCutoff` at every intersection, letting gaps between pine needles show through in the frame, shadows, and reflections. Compare the same view [opaque](renders/lodge_needles_opaque.png) vs. [masked](renders/lodge_needles_mask.png). Lighting combines the Misty Pines panorama with area and point lights.
- **Dielectric glass.** Front windows (including the gable triangle) have 21 mm thickness and IOR 1.48. Rays refract at each boundary via Snell's law, choose reflection vs. transmission by Fresnel with total internal reflection, and sample GGX microfacet normals. Volumetric absorption supports `attenuationColor` and `attenuationDistance` from `KHR_materials_volume`. Medium tracking requires closed geometry with outward normals.
- **Volumetric mist.** Inside the box defined by `scene.world.mist` (`center`, `size`), the renderer samples free-flight distances with extinction `density` (m⁻¹), scattering albedo `color`, and Henyey–Greenstein `anisotropy` (0 = isotropic, positive = forward scattering).
- **Direct light & caustics.** Point and area lights build one frame-wide photon map, importance-sampling glass triangles by lamp power, distance, and projected area. Photons propagate through real glass boundaries and deposit flux on the first diffuse hit or mist vertex. Direct shadow rays skip transmissive glass paths to avoid double counting. Because flat panes cancel refraction across parallel faces, focusing is clearest on the [glass sphere](renders/glass_caustic.png); [tests/test_caustics.py](tests/test_caustics.py) verifies that moving the lamp moves the caustic spot even when the sphere sits behind the camera. `scene.render.caustic_photons` accepts `10,000`–`4,000,000` and `caustic_radius` accepts `0.001`–`2 m` (mist uses 6× that radius). Paths cap at 16 bounces; panorama and emissive-mesh light is traced from camera paths only.
- **Version progression.** Cameras, FOV, and focus match across all four Agent3D revisions. Revision 2 added the back surface and closed edges of the triangular window; v3 and v4 share v2 geometry byte-for-byte. Revision 3 pushed mist behind the rear wall, added a broad light over the forest, and applied `+0.45 EV` `exposure_bias` on the dock view (before bias, dock MAE was `18.71`; see [neutral dock v3](renders/lodge_dock_neutral.png)). Adding caustics in v3 changed terrace MAE by `-0.06`, dock MAE by `+0.06`, and lake MAE by `< 0.01`. Revision 4 restored original lighting, mist (`volume_bounces = 0`), and uniform `+0.08 EV` Cycles exposure, wired `web/misty_pines.hdr` with 2D CDF sampling, exact sRGB EOTF, `AgX - Medium High Contrast`, VNDF-GGX with metal multiscattering, MIS, emissive-mesh NEE, `visible_glossy`/`visible_transmission` flags, and removed baked AO multiplication on base color.

| Version | Lake | Terrace | Dock |
|---|---|---|---|
| v1 · previous renderer | [PNG](renders/lodge_agent3d_lake.png) | [PNG](renders/lodge_agent3d_deck.png) | [PNG](renders/lodge_agent3d_dock.png) |
| v2 · new optics, original light | [PNG](renders/lodge_optics_lake.png) | [PNG](renders/lodge_optics_deck.png) | [PNG](renders/lodge_optics_dock.png) |
| v3 · adjusted light & rear mist | [PNG](renders/lodge_final_lake.png) | [PNG](renders/lodge_final_deck.png) | [PNG](renders/lodge_final_dock.png) |
| v3 · same light with caustics | [PNG](renders/lodge_caustics_lake.png) | [PNG](renders/lodge_caustics_deck.png) | [PNG](renders/lodge_caustics_dock.png) |
| v4 · AgX, HDRI & updated materials | [PNG](renders/lodge_v4_lake.png) | [PNG](renders/lodge_v4_deck.png) | [PNG](renders/lodge_v4_dock.png) |
| Cycles · saved reference | [PNG](renders/lodge.png) | [PNG](renders/lodge_deck.png) | [PNG](renders/lodge_dock.png) |

<img src="renders/lodge_v4_comparison.png" alt="Three-view comparison of Agent3D v4 and Cycles" width="100%" />

**Re-render and rebuild commands** (add `--size 800x500 --spp 8` for quick drafts; omit `--fetch` once assets from [examples/lodge_sources.json](examples/lodge_sources.json) are cached with SHA-256 verification):

```sh
for view in lake deck dock; do
  .venv/bin/python examples/lodge_photo.py "$view" "renders/lodge_current_${view}.png" --revision 4
done
.venv/bin/python examples/caustics.py renders/glass_caustic.png
.venv/bin/python examples/lodge_compare.py

# Build a standalone copy of the project
.venv/bin/python examples/lodge.py projects/lodge_copy .runtime/lodge --fetch
.venv/bin/python examples/lodge_photo.py lake renders/lodge_copy.png --project projects/lodge_copy
```

</details>

---

### Mountain Valley Diorama

<img src="renders/valley.png" alt="Mountain Valley Diorama rendered with Bob" width="100%" />

Open **Mountain Valley** in Studio or run `./start.sh demos/valley`. A central river with a wooden bridge links six houses, a windmill, a field, a pasture, and a dock. The 12-second `valley` clip embedded in the GLB animates the windmill blades, a rocking sailboat, and five flying birds.

- **Complexity:** 544 objects, 265,921 triangles (houses and windmill parts are individually selectable; repeating terrain elements are batched by material).
- **Files:** [GLB model](demos/valley/assembly-001.glb) · [Generator script](examples/valley.py) · Locally generated video: `renders/valley.mp4`
- **Customize:** edit [examples/valley.py](examples/valley.py) and generate a new copy with `.venv/bin/python examples/valley.py projects/valley_copy`. Keep `assets/` with the GLB files and history when moving an editable project.

---

### Robot Factory & Live MuJoCo Physics

<table>
  <tr>
    <td width="50%"><img src="renders/factory_live.png" alt="Live MuJoCo robot factory physics in Studio" width="100%" /><br/><sub><b>Live 576 Hz physics</b> · servo-driven contacts in Studio</sub></td>
    <td width="50%"><img src="renders/factory_jam.png" alt="Press obstacle stall stop in Studio" width="100%" /><br/><sub><b>Obstacle stall test</b> · press halted on contact stop</sub></td>
  </tr>
</table>

Select **Robot Factory** in Studio or run `./start.sh demos/factory`. The project stores two 20-second clips at 24 fps:

- **v1 (`production`)** — keyframed motion and two-link manipulator kinematics (locally generated video: `renders/factory.mp4`).
- **v2 (`contacts`)** — pallet on rollers, 707 parts, and 126,312 triangles with pre-recorded MuJoCo physics baked into [demos/factory/assembly-002.glb](demos/factory/assembly-002.glb) (no extra dependencies required for playback; locally generated video: `renders/factory_contacts.mp4`).

Links: [5-run telemetry JSON](renders/factory_contacts.json) · [Drive test results JSON](renders/factory_drives.json)

**Live physics benchmark** (`examples/benchmark_factory_drives.py`, full 18.75 s cycle without model compilation, network, or rendering):

| Solver Rate | Compute Time (18.75 s cycle) | Speedup vs. Real Time | Max Penetration |
|---|---:|---:|---:|
| 288 Hz | 0.82 s | 22.9× | 1.39 mm |
| 576 Hz | 1.43 s | 13.1× | 0.52 mm |
| 1152 Hz | 2.86 s | 6.6× | 0.42 mm |

<details>
<summary><b>Live physics controls, stall thresholds &amp; regeneration commands</b></summary>

<br/>

In the baked **v2** clip, MuJoCo simulates the torso, both feet, head, and antenna under gravity, actuators, and contact forces. Friction jaws hold the head; a magnet and two joints lock on contact. The press locks the head at `7.85 s`, the antenna snaps in at `11.38 s`, the robot transfers to the cart at `12.5 s`, and after the shutter closes at `18.75 s` parts reset procedurally. The contact geometry is simplified, tool/pallet/cart trajectories are prescribed in the baked clip, and the built-in `rigid_body` solver is unchanged.

**Interactive live mode** — install `uv pip install -e '.[contacts]'`, run `./start.sh demos/factory`, switch to the `contacts` revision, and click **Live Physics** next to the timeline. The local server steps MuJoCo at a fixed `1/576 s` and streams live poses, per-update peak forces, max penetration since reset, and lock timestamps:

- **12 force-limited servo drives**: shoulder, elbow, and wrist on both arms, two jaws, press, conveyor pallet, lift, and cart (gravity-compensated; 34 conveyor rollers rotate from actual pallet travel). Self-collisions between mechanisms are disabled.
- **Drive resistance**: scales viscous damping across all axes (at 100% and 1 m/s or 1 rad/s, resistance matches peak axis force/torque). Hover any indicator row to inspect force and tracking error.
- **Obstacle stall test**: place a red stop in front of the conveyor, either arm, or the press (contact starts at a 1 mm gap). A stall triggers when force reaches **≥ 98%** of the limit and error exceeds **20 mm / 0.02 rad**, sustained for **≥ 0.1 s** with motion within **20 mm / 0.02 rad**.
- **Controls & presets**: live sliders for jaw friction, foot friction, gravity, and resistance (e.g., drop grip friction to `0.005` at 2 s). **Nudge** applies an impulse toward the platform edge (advancing one frame when paused); **+1 frame** runs 24 solver steps; **Reset** preserves slider values; presets include nominal, slippery grip, slippery feet, and lunar gravity. **Exit** returns to the original clip without modifying history or GLB files.

Before drives were added, the 576 Hz cycle took `1.22 s` (median of 3 runs). At 25% resistance the build completed; at 70% the press stalled at `8.10 s` without an added stop. All four obstacle tests halted their targeted mechanism (`passed: false` in JSON with stall details in `stall`; force/error units are `N`/`m` for linear axes and `N·m`/`rad` for rotational axes).

```sh
# Benchmark drives without writing a revision
.venv/bin/python examples/benchmark_factory_drives.py /tmp/factory_drives.json

# Playwright UI verification for live controls
.venv/bin/python tests/factory_live_ui_test.py

# Regenerate a standalone factory project with both revisions and benchmarks
uv pip install -e '.[contacts]'
.venv/bin/python examples/factory.py projects/factory_copy
.venv/bin/python examples/factory_contacts.py projects/factory_copy --expected 1 --benchmark projects/contacts.json
```

Passing criteria in `--benchmark`: all 3 locks engaged, both feet contacting both supports, delivery error `< 30 mm`, max penetration `< 2 mm`, no falls to the floor, and zero solver warnings. Failed runs remain in the JSON report.

</details>

---

<a id="code-mode"></a>
## AI Agent Integration: Code Mode, Python SDK & MCP

| Interface | Best For | Entry Point |
|---|---|---|
| **MCP `run_code`** | Multi-step builds, loops, math, mesh import, and rendering in one turn | `agent3d-mcp <project_dir>` |
| **MCP `assembly`** | Single atomic operations (`catalog`, `patch`, `material`, `render_photo`) | `agent3d-mcp <project_dir>` |
| **Python SDK (`Scene`)** | Scripts, tests, and procedural demo generators | `from agent3d.sdk import Scene` |
| **CLI** | One-off terminal and CI commands outputting JSON | `.venv/bin/python -m agent3d.assembly` |
| **Studio HTTP API** | Interactive viewer, history, comparison, GLB/GIF/MP4 export | `./start.sh --no-browser` |

```python
from agent3d.sdk import Scene

with Scene("demos/my_scene") as s:
    s.apply(spec)
    s.add_asset("arch_frame", id="arch", at=[0, 0.28, 0.18], material={"preset": "titanium"})
    s.import_mesh("/path/to/prop.glb", id="prop", at=[0.11, -0.02, 0.11])
    s.set_lighting("gallery")
    s.set_params(orb_r=0.095)
    photo = s.render_photo("640x480", spp=16)
    print(s.summary(), photo["file"])
```

MCP clients without shell access can run the same workflow through `run_code(code)` (exposes `scene`, `math`, `json`, `print(...)`, and return value `result = ...`; file I/O and imports are disabled). Launch the stdio server with `agent3d-mcp <project_dir>` or `.venv/bin/python -m agent3d.server <project_dir>`.

---

<a id="capabilities"></a>
## Studio 2.1 Capabilities

| Feature | Details |
|---|---|
| **29 PBR material presets** | Including `anodized_black`, `titanium`, `frosted_glass`, `carbon_fiber`, `matte_plastic`, `velvet`, `terracotta`, `obsidian`, and `emissive_cyan`. |
| **8 studio lighting presets** | Including `product_white`, `cyberpunk`, and `gallery`. |
| **Procedural asset library (`add_asset`)** | `pedestal_round`, `display_plinth`, `studio_backdrop`, `crate_beveled`, `hex_tile`, `arch_frame`, `lamp_spot`, and `gear_blank`. |
| **Mesh generation gateway (`generate_mesh`)** | Built-in offline generator or external HTTP endpoint (`MESH_GEN_URL`, optional `MESH_GEN_API_KEY`), routed through `import_mesh` and `glb_tools` verification. |
| **Capabilities API** | `GET /api/presets` returns all materials, lighting presets, assets, and available mesh generators. |

---

<a id="structure"></a>
## Repository Structure

```text
src/agent3d/
├── desk.py               # Legacy desk CLI and root path constants (HERE, WORK, DEMOS, EXAMPLES, WEB)
├── assembly.py           # Transactional ops, SHA-256 revision history, file locking, rollback
├── solid.py / graph.py / model.py
│                         # Parametric CSG (mode=solid), support graph, and solver
├── glb_tools.py / mesh_io.py / mesh_stage.py / physics.py
│                         # Native glTF 2.0 I/O & checks, UV/Edit/Sculpt/Shape Keys, Rigid Body & Cloth
├── materials.py          # 29 PBR presets, 8 lighting presets, procedural shaders, native photo render
├── assets.py             # Procedural studio asset library (add_asset)
├── mesh_gateway.py       # Offline & HTTP mesh generation gateway (generate_mesh)
├── solid_native.py / animate_native.py / fx_stage.py / views.py
│                         # manifold3d CSG compiler, animation/rigs, procedural FX, and 4-view renderer
├── native_photo.py / native_photo.cpp
│                         # Optional CPU path tracer (Embree 4 + OIDN 2 + OpenMP)
├── gpu_photo.py / gpu_photo.cpp / gpu_photo.comp
│                         # Standalone fast Vulkan preview (gpu_fast)
├── geo_nodes.py          # Pure-Python Geometry Nodes DAG engine & procedural fields
├── rigging.py            # glTF 2.0 skinning, auto-weights, 2-bone pole IK, FABRIK & constraints
├── sculpt.py             # 10-brush sculpting, symmetry, masking & conforming local subdivision
├── platform_utils.py     # Cross-platform locking, cache dirs & process groups
├── factory_live.py / factory_physics.py / factory_drives.py
│                         # Live MuJoCo session manager, physics world, and servo drive models
├── studio.py             # Local HTTP server (projects, presets, history, previews, GLB/GIF/MP4)
├── sdk.py                # Code Mode Python SDK (Scene) and sandboxed run_code_snippet
└── server.py             # MCP stdio server (assembly, run_code, desk)

demos/                    # joint, flange, enclosure, rack, lamp, character, showcase, factory,
                          # valley, lodge, physics, lidar_scan, lidar_pointnet_hag,
                          # lidar_diorama_conflict, demo
examples/                 # JSON scene specs, demo generators, and benchmark scripts
docs/                     # Concise English reference for AI agents
tests/                    # Unit tests, Playwright E2E scripts, and LLM/VLM benchmark harness
web/                      # Studio browser frontend (WebGL 2 / Three.js)
```

> JSON schema fields `blender_ops` and action `blender_op` are retained for backward compatibility and execute entirely in Python + `manifold3d`.

---

<a id="documentation"></a>
## Documentation

Concise reference guides designed for both humans and AI agents live under [docs/](docs/README.md):

| Guide | Contents |
|---|---|
| [docs/README.md](docs/README.md) | Overview, interface selection, core invariants, and typical agent loop |
| [docs/mcp-and-sdk.md](docs/mcp-and-sdk.md) | MCP tools (`assembly`, `run_code`, `desk`), Python SDK `Scene`, CLI, and HTTP API |
| [docs/scene-spec.md](docs/scene-spec.md) | `mode: "solid"` schema, primitives, `ops`, assets, imports, and `blender_ops` |
| [docs/materials-lighting-render.md](docs/materials-lighting-render.md) | PBR presets, shaders, lighting, mist, `agent3d` path tracer, AgX, HDRI, caustics |
| [docs/animation-and-physics.md](docs/animation-and-physics.md) | Keyframes, rigs, IK, `jiggle`, GIF/MP4 export, `rigid_body`/`cloth`, live MuJoCo |
| [docs/verification-and-troubleshooting.md](docs/verification-and-troubleshooting.md) | Automated geometry checks, `faces`/`preview`/`diff`, Cycles MAE, common errors |

---

<a id="verification"></a>
## Verification & Benchmarks

```sh
# All unit tests
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v

# Playwright E2E UI tests
.venv/bin/python tests/studio_test.py
.venv/bin/python tests/v07_ui_test.py
.venv/bin/python tests/v08_ui_test.py
.venv/bin/python tests/v09_ui_test.py
.venv/bin/python tests/v10_ui_test.py
.venv/bin/python tests/factory_live_ui_test.py
.venv/bin/python tests/lodge_ui_test.py

# Planning provider benchmarks
.venv/bin/python tests/benchmark_llm.py --provider local
.venv/bin/python tests/benchmark_llm.py --provider mock
# With live API credentials:
# OPENAI_MODEL=gpt-4.1 OPENAI_API_KEY=... .venv/bin/python tests/benchmark_llm.py --provider openai
# .venv/bin/python tests/benchmark_llm.py --provider all-configured
```

Live calls to cloud LLMs, Codex CLI, and Ollama are not run in the default unconfigured environment; the HTTP loop and JSON planning flow are verified against a loopback simulator via `tests/benchmark_llm.py --provider mock`.

---

## License & Credits

Agent3D Studio is licensed under **[GPL-3.0-or-later](LICENSE)**.

The Lakeside Lodge showcase uses CC0 assets from [Poly Haven](https://polyhaven.com/license):
[Rough Wood](https://polyhaven.com/a/rough_wood) · [Stained Pine](https://polyhaven.com/a/stained_pine) · [Black Painted Planks](https://polyhaven.com/a/black_painted_planks) · [Weathered Brown Planks](https://polyhaven.com/a/weathered_brown_planks) · [Forest Ground 04](https://polyhaven.com/a/forest_ground_04) · [Mossy Rock](https://polyhaven.com/a/mossy_rock) · [Rock Moss Set 01](https://polyhaven.com/a/rock_moss_set_01) · [Pine Bark](https://polyhaven.com/a/pine_bark) · [Fir Tree 01](https://polyhaven.com/a/fir_tree_01) · [Fern 02](https://polyhaven.com/a/fern_02) · [Misty Pines](https://polyhaven.com/a/misty_pines).
