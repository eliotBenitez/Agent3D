# Agent3D · Agent Documentation

Concise reference covering every interface, scene schema, PBR material system, renderer, animation/physics feature, and verification workflow in Agent3D. Load only the topic file you need to keep context usage low.

[Большие сцены в SDK и MCP](streaming.md)

[Жидкости, дым и огонь в SDK и MCP](fluids.md)

[Волосы, шерсть и частицы в SDK и MCP](hair-and-particles.md)

## Choosing an Interface

| Task | Recommended Interface | Why |
|---|---|---|
| Multi-step build, loops, math, import + render in 1 turn | MCP `run_code` (Code Mode) | Single call with pre-bound `scene: Scene`, returns compact `summary` and `result` |
| Single atomic operation (`catalog`, `patch`, `material`, `render_photo`) | MCP `assembly` | Minimal code, strict typing for `action`, `data`, and `expected` |
| Python scripts, tests, demo generators | SDK `agent3d.sdk.Scene` | Direct programmatic access with context manager support |
| One-off terminal / CI commands | CLI `.venv/bin/python -m agent3d.assembly` | No MCP client required; outputs JSON |
| Interactive viewer, comparison, live factory physics | Studio HTTP API (`./start.sh --no-browser`) | Loopback WebGL 2 server at `http://127.0.0.1:8796/` |

## Core Invariants

1. **Coordinate system and units**: right-handed, **Z up** (`+X` right, `+Y` back/into scene, `+Z` up), positions and dimensions in **metres**, `rotate` as Euler XYZ in **degrees**. Converted to Y-up automatically on glTF export.
2. **Identifiers**: match `^[a-z][a-z0-9_]{0,35}$`; `floor` is reserved. Exported `.glb` nodes use prefix `p_<id>`, materials use `m_<id>`.
3. **Transactions and optimistic locking**:
   - Every write (`apply`, `set`, `patch`, `region`, `material`, `animate`, `blender_op`, `import_mesh`, `add_asset`, `generate_mesh`, `rollback`) requires `expected` equal to the current revision (`0` for a new project).
   - History lives in `<project>/assembly.json`, geometry in `<project>/assembly-NNN.glb` with SHA-256 verification and `glb_tools.py` checks.
   - Mismatched `expected` fails with `Stale revision` and leaves history untouched.
4. **Zero Blender / Zero Bob dependency**: geometry compiles natively through Python + `manifold3d` (`solid_native.py`), animations/rigs through `animate_native.py`, FX through `fx_stage.py`, and photo/video/4-view rendering through the native C++ CPU/Vulkan path tracer (`render.engine = "agent3d"` / `"agent3d_gpu"`, Embree 4 + Open Image Denoise 2 + OpenMP).

## Typical Agent Loop

1. **Discover**: call `catalog` (no `expected` needed) to inspect material presets, scene lighting presets, curated assets, import formats, and mesh generators. For existing projects, call `query` or `scene.summary()`.
2. **Build / edit**: compose scenes via `run_code` or `apply`/`patch`/`add_asset`/`import_mesh`. For local `.glb`/`.obj`/`.stl` files, always pass `path` (not base64 `content`).
3. **Verify geometry**: run `verify` and `query` (check `bounds`, `volume`, `genus`, `surface_hits`); use `faces` and `preview` (4 orthographic PNGs) when checking alignment.
4. **Render / compare**: run `render_photo` (draft `800x500`, `16 spp` → final `1920x1200`, `64 spp`), `render_video` (for animated scenes), or `diff` (against reference views).

## Index

- [SDK and MCP roadmap (Русский)](sdk-mcp-blender-checklist.md) — Blender capability checklist, priorities and agent handoff log.
- [modeling.md](modeling.md) — modifier and Shader Nodes reference, SDK edits and backend comparison.
- [agent-sessions.md](agent-sessions.md) — spatial queries, named drafts, incremental CPU/Vulkan preview, render passes, OpenEXR and the interactive inspector.

- [mcp-and-sdk.md](mcp-and-sdk.md) — MCP tools (`assembly`, `run_code`, `desk`), Python SDK `Scene`, CLI, and Studio HTTP API.
- [scene-spec.md](scene-spec.md) — `mode: "solid"` schema, all primitives and `ops`, curated assets, mesh imports, hybrid `blender_ops`, and legacy support-graph mode.
- [materials-lighting-render.md](materials-lighting-render.md) — PBR materials, presets, shaders, lighting, mist, native CPU path tracer (`engine: "agent3d"`, AgX, HDRI, caustics, Cycles parity).
- [animation-and-physics.md](animation-and-physics.md) — keyframes, procedural rigs, IK, `jiggle`, GIF/MP4 export, `rigid_body`/`cloth`, and live MuJoCo factory physics.
- [verification-and-troubleshooting.md](verification-and-troubleshooting.md) — automated geometry checks, `faces`/`preview`/`diff`, Cycles MAE benchmarks, common errors, and test commands.
