# Repository Guidelines

## Project Structure & Module Organization

Agent3D Studio runs purely on Python, `manifold3d`, and the native `agent3d` C++/Vulkan path tracer with a clean `src/` layout (zero Blender, zero Bob):

- `src/agent3d/` — core package: `studio.py` (loopback Review Viewer HTTP server — editing happens via MCP/SDK/CLI), `server.py` (MCP stdio server with `assembly`, `run_code`, `desk`), `sdk.py` (Code Mode `Scene` API and `run_code_snippet`), `assembly.py` (transactional revisions), `desk.py` (legacy desk CLI and root path constants), `graph.py` (support graph), `glb_tools.py` (glTF 2.0 I/O and verification), `solid_native.py` (`manifold3d` CSG compiler), `animate_native.py` (glTF 2.0 animation/rig compiler & video/GIF renderer), `fx_stage.py` (procedural terrain/foliage/point-cloud/beam/label FX), `views.py` (native 4-view orthographic renderer with `embreex` fallback), `materials.py` (PBR and lighting presets), `assets.py` (procedural studio asset library), `mesh_gateway.py` (pluggable mesh generation gateway feeding `import_mesh`).
- `demos/` — bundled demo projects (e.g., `demos/lamp`, `demos/joint`, `demos/physics`) containing `assembly.json` and numbered `.glb` revisions.
- `examples/` — JSON specifications for scenes and tests.
- `tests/` — `unittest` modules (`test_*.py`), Playwright E2E scripts (`studio_test.py`, `factory_live_ui_test.py`, `lodge_ui_test.py`, `mountain_town_v2_ui_test.py`), and LLM/VLM benchmark harness (`benchmark_llm.py`).
- `web/` — browser frontend assets and third-party libraries (`web/vendor/`).
- `docs/` — detailed agent documentation starting at [docs/README.md](docs/README.md) (MCP/Code Mode/SDK/CLI/HTTP, `mode=solid` scene spec, PBR materials & `agent3d` CPU path tracer, animation/physics, verification & troubleshooting).

## Setup & Local Development

Run commands from the repository root on Linux with Python 3.12 or newer.

- `uv venv --python 3.12 .venv` creates the virtual environment.
- `uv pip install -r requirements-dev.txt` installs pinned dependencies.
- `uv pip install -e '.[contacts]'` installs optional MuJoCo/NumPy dependencies for live robot factory physics.
- `./start.sh` starts Studio at http://127.0.0.1:8796/ and opens a browser.
  Use `./start.sh --no-browser` to skip opening the window.

Studio serves the frontend directly. Use a WebGL 2 browser. Zero external 3D suite
or Bob executable is required. MP4 export requires `ffmpeg`. Native photo rendering
(`render.engine = "agent3d"`) compiles `src/agent3d/native_photo.cpp` on demand
into `$XDG_CACHE_HOME/agent3d` (or `~/.cache/agent3d`) and requires `g++` with
OpenMP, `glm`, `embree4`, and `OpenImageDenoise 2`.

## Rendering

Run renders via Google Colab using the `colab-mcp` MCP server with `"Hardware accelerator"` set to **`L4 GPU`**.

## Coding Style & Naming Conventions

Use four spaces in Python, `snake_case` for functions and variables, and
`PascalCase` for classes. Follow the JavaScript modules in `web/` with
two-space indentation, `camelCase` functions, and explicit imports.
Match surrounding formatting. The repository has no shared lint configuration.

## Testing Guidelines

Add `unittest` cases in `tests/test_<feature>.py` with methods named
`test_<behavior>`. Use temporary directories for tests that write revisions.
Keep Playwright UI tests revision-agnostic (derive initial `base` from `assembly.json`)
and write temporary screenshots into `tempfile.TemporaryDirectory()`.

- `.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v` runs all unit tests.
- `.venv/bin/python tests/studio_test.py` runs the main Playwright Review Viewer + MCP check.
- `.venv/bin/python tests/factory_live_ui_test.py` and `.venv/bin/python tests/lodge_ui_test.py` run the live factory physics and lakeside lodge UI checks.
- `.venv/bin/python tests/benchmark_llm.py --provider local` and `--provider mock` run the benchmark harness.

## Commits & Pull Requests

Use short imperative subjects such as `Reject cyclic assembly dependencies`.
Describe the behavior change, link relevant issues, and list the checks you ran.
Include screenshots for visible Studio changes or before-and-after renders for geometry changes.
