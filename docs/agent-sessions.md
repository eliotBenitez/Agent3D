# Agent work sessions

Install the spatial and OpenEXR dependencies with `uv pip install -e '.[agents]'`. For live factory poses also install the `contacts` extra. The [native renderer dependencies](materials-lighting-render.md) apply to rendering. Spatial queries run without the C++ photo executable. Open an existing project or create the first revision with `scene.apply(doc)`.

## A single Code Mode turn

```python
s = scene.session(name="layout")
s.annotate("desk", role="table", tags=["furniture"])
table = s.find("table")
s.place("cup", on=table.surface("top"), near=table.edge("front"), margin=.12)
check = s.check_support("cup")
camera = s.suggest_camera("cup")["camera"]
frame = s.preview(camera=camera, size=(640, 400), spp=8, passes=True, exr=True)
result = {"support": check, "frame": frame, "report": s.inspect(), "viewer": s.dashboard()}
```

All edits above stay private. Use `scene.session(name="layout").commit()` to write one revision after review. Call `discard()` to restore the baseline, `reload()` to replace the draft with the latest project revision or `scene.close_session("layout")` to free resources. A context manager closes the draft on exit. Use `persistent=False` for an independent context. Use separate session names for competing edits. A draft belongs to its Engine process. Exiting that process loses uncommitted changes.

The MCP tool `agent_session` shares named drafts with `run_code`. Pass method arguments in `data`, such as `{"operation":"pick","session":"layout","data":{"x":320,"y":200,"size":[640,400]}}`. The reply includes current generation and base revision. Supply `generation` for compare-and-swap within a draft. MCP commit requires `expected` equal to the base revision. Another writer advancing the project blocks stale commits. A clean named draft refreshes on its next lookup. Ordinary assembly calls still operate on committed state.

## Spatial queries

Coordinates are in metres, Z up. Object names omit the GLB prefix `p_`. Roles and tags are explicit revision data in `spec.semantics`. The graph includes group, shape, hierarchy and support relationships. `graph(contacts=True)` adds measured relationships. `select(name)` returns a serializable descriptor. SDK `find` returns an object handle and rejects ambiguous matches.

- `anchor(name,"top_front_left")` addresses world-aligned bounds. `openings(name,side="top")` finds inner loops on a planar cut slightly inside the bounds. `section(name,point,normal)` returns world-space line segments.
- `raycast(origin,direction,only=None,exclude=(),max_distance=...)`, `closest_point(name,point)` and `sample_surface(name,count=1,side=None,seed=0)` operate on mesh triangles. Alpha cutouts are respected for ray visibility. Glass counts as a visible surface.
- `distance(a,b)` returns minimum surface distance, nearest points and a relation. `collisions(name=None,clearance=0)` uses bounds pruning and FCL. Contact versus penetration and enclosure use sampled containment on watertight meshes. Surface distance can be positive for enclosed objects. `self_intersections(name,limit=32)` looks for non-adjacent triangle contacts.
- `place` uses an upward support, an optional edge and a vertical projection. It restores the prior state on obstruction. `check_support` probes the lowest faces and assumes a ground plane at Z=0. These are geometric checks, not a stability simulation.
- `pick(x,y,size,camera)` uses full-frame, top-left pixel coordinates. `pixel(x,y)` reads crop-local frame data. Both return zero-based primitive and face numbers. `component(primitive,face,mask=True)` selects a connected region across welded edges. Mesh edits apply to the owning object.
- `check_visibility(name,size,camera)` compares first hits against the isolated object. `suggest_camera(name)` ranks eight views by projected visibility. Both use a pinhole camera.

## Invalidation and simulation

`move(name,at=...)` uses an absolute world origin, `delta` is a world offset and `rotate` is local XYZ in degrees. Scale targets imports. Use `set_params` for procedural dimensions. The support graph constrains height. `update_material(name,roughness=.45)`, `move_light(0,power=120,z=3)` and `camera(at=...,look=...)` edit the solid specification.

The CPU worker keeps textures, panorama, emitter tables, Embree geometry and photon map in memory. Transforms update changed primitives. Materials update factors. Changed lighting, changed objects and sample-count changes invalidate the photon map. Camera edits reuse it. Topology changes stage a replacement GLB and restart workers. Commit uses the regular assembly builder and verification. Use `backend="gpu"` for Vulkan path tracing with GPU shading, resident buffers, BLAS/TLAS or compute BVH refitting on transforms, reusable GPU post-processing buffers, crops and diagnostic passes. See [shared transport](modeling.md) for requirements and `compare_backends`.

`physics(steps=24,grip=1.5,traction=1.2,gravity=9.81,drag=0)` advances the existing MuJoCo factory model. The solver state persists in the session. Use `reset=True` to reset. Simulation poses affect spatial queries and renders and are not baked into commits.

## Diagnostics

`preview(size=(960,600),region=(320,160,320,320),passes=True,exr=True)` traces only the requested rectangle (left, top, width, height). Full-frame seeds and perspective are preserved. Denoising and bloom at crop edges may differ. The result gives absolute files in a unique project subdirectory. `passes=["normal","depth"]` limits PNG exports. `mask(name)` writes a binary mask. `dashboard()` writes a local HTML inspector with layer switching, object highlighting and depth. Keep it beside the PNGs.

- Beauty is the denoised display image. OpenEXR RGB is pre-denoise scene-linear radiance. Direct plus indirect equals raw RGB. Diffuse and specular classify surface response. Emission, sky, transmission and volume are overlapping path contributions. Variance is sample luminance variance.
- Position, depth (distance along the ray), normal, albedo, object and material ID, primitive and face use the first pinhole hit. Numeric ID channels use 0 for background and start at 1. Cryptomatte object/material channels have a single full-coverage sample per pixel. Motion is screen displacement from the previous diagnostic frame, for camera and affine object motion. Topology changes reset it.
- `inspect(physics=True,deep=True)` adds contact, support, self-intersection and UV overlap analysis. Large meshes can make these optional checks expensive. Overlapping UVs can be intentional for tiling. The default report includes normals, open meshes, missing UVs, texel density, brightness, clipping, variance, object coverage and border contacts.
- `compare(reference)` compares against an image path at the current framing. It reports mean absolute RGB differences by object, up to eight high-error tiles and a difference image at 4× gain. Run before `dashboard()` to include that image.

Run `.venv/bin/python examples/agent_session.py` with the lodge assets available to produce the interactive example (`renders/agent_diagnostics/index.html`) and multilayer EXR. The demo reads a temporary copy and leaves project history unchanged.
