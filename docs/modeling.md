# Agent3D 2.0 · Modeling, Shader Nodes and shared transport

Install with `uv pip install -e '.[modeling]'`. This extra includes the agent tools. Rendering also needs the [native toolchain](materials-lighting-render.md). Run `.venv/bin/python examples/material_lab.py` to rebuild the paired stills. Add `--lodge` to refresh the three lodge views, per-view difference maps and timing report in the comparison viewer (`renders/material_lab/index.html`). The example uses a temporary project. To open a fresh editable copy in Studio, run the following once from the repository root.

```sh
.venv/bin/python - <<'PY'
from agent3d.sdk import Scene
from examples.material_lab import material_lab
with Scene("projects/material_lab") as scene:
    scene.apply(material_lab(), expected=0)
PY
./start.sh --no-browser projects/material_lab
```

## Editing

Each solid document can map object IDs to ordered lists in `modifiers` and to individual graphs in `shader_nodes`. Objects, imported meshes and Geometry Nodes outputs share the same namespace. The source remains in the revision. The GLB contains the evaluated mesh and portable maps. The stack runs before legacy mesh edits and rigging. Apply recipes before skinning. Cross-object dependencies are evaluated first. Cycles and duplicate keys fail the edit. Numeric inputs accept `"$parameter"` references.

```python
with scene.session() as draft:
    draft.modifier("metal", "spin", angle=35)
    draft.modifier("metal", "form", enabled=False)
    draft.modifier("metal", "spin", index=1)
    print(draft.recipes("metal"))
    draft.shader_nodes("metal", {
        "nodes": {
            "grain": {"type": "noise", "scale": [2, 2, 12], "detail": 5},
            "tint": {"type": "color_ramp", "factor": "grain",
                     "stops": [[0, "#232938"], [1, "#cb966e"]]},
            "finish": {"type": "principled", "color": "tint", "metallic": .85,
                       "roughness": .32, "anisotropy": .55, "clearcoat": .3}
        },
        "output": "finish", "resolution": 512
    })
    print(draft.compare_backends(size=(640, 400), spp=8))
    draft.commit()
```

Use `remove=True` to delete a modifier and `shader_nodes(name, None)` to return to the base material. A new modifier requires a unique key and a type. Existing keys accept partial updates. Indices start at zero. `Scene.modifier` and `Scene.shader_nodes` commit immediately. MCP `assembly` accepts actions `modifier` with `{id,key,type,...}` and `shader_nodes` with `{id,graph}`. MCP `agent_session` uses `name` in place of `id`. Query `catalog` for `modifier_types` and `shader_node_types`. Studio provides the same edits in the inspector, including a node list, socket links and JSON editing.

## Modifier parameters

Lengths use metres, angles use degrees and axes are local lower-case x, y or z. Up to 64 modifiers can be stored per object. Evaluated meshes are limited to two million triangles per operation.

| Type | Inputs and behavior |
|---|---|
| subdivision | Catmull–Clark on recovered planar faces, levels 1–5, crease 0–1. Non-planar regions remain triangulated on input. |
| bevel | Positive width, segments 1–32, profile 0–1, optional weights keyed by source vertex number. Use closed meshes with simple convex faces. Inspect concave corners for overlap. |
| boolean | Closed target, operation difference, union or intersection via Manifold. hide_target hides the cutter in Studio and native photos. |
| mirror | axis, offset, bisect, weld, precision in decimal places. Bisect keeps the positive half. |
| array | count, offset vector or arc-length sampled curve of XYZ points, optional align and axis. |
| shrinkwrap | target, strength, offset along the nearest triangle normal. |
| surface_deform | target, bind positions in the source object's local space, strength, offset. Keep target vertex order and connectivity unchanged after binding. |
| lattice | offsets as an X × Y × Z array of XYZ displacements over the local bounds. |
| weighted_normal | Area weighting exponent power. Place after geometry edits. |
| displace | Scalar graph, midlevel and strength. Uses the current vertices and normals. |
| decimate | faces or ratio. Locks borders and protects UV seams. The result can exceed the requested budget. |
| voxel_remesh | pitch in metres, solid voxel fill and marching cubes. |
| retopology | Voxel reconstruction and constrained triangle simplification using pitch and faces or ratio. Output is triangular. |
| smooth, solidify | Taubin iterations and strength, or shell thickness. |
| twist, bend | axis and angle across the local extent. |

Topology edits can change vertex and face indices. Use object names and stack keys for edits. Each revision records face counts per active stage in geometry. UV transfer across topology changes uses nearest-triangle interpolation and can require a new unwrap around cuts.

## Shader graph

Use up to 128 named nodes and a principled or mix_shader output. References are node names or `@name`. Hex colors are sRGB, numeric colors are linear. Graphs bake into the GLB with a generated UV atlas at resolution 16–1024. Set `use_uv` to true for an existing non-overlapping UV set. Constant materials bypass unwrapping. Texture indices refer to the imported bundle. Embedded textures remain in the GLB.

- Coordinates include position, normal, generated, uv and object_info (local extents). Mapping uses vector, scale, rotation and offset.
- Noise accepts detail and seed. Voronoi accepts seed. Wave and gradient take an integer axis. Checker, image and triplanar use the same coordinate transforms. Image and triplanar take index and optional srgb.
- Math uses a, b and operation from add, subtract, multiply, divide, power, min, max, mod, sin, cos or abs. Mix and mix_shader use a, b and factor. Color_ramp and curve take factor and ordered stops. Value and color take value.
- AO uses samples and distance. Curvature interpolates angular defects. Bump and displacement take height, midlevel and strength. Connect them to the corresponding principled inputs. Use enough vertices for geometric displacement.
- Principled accepts color, roughness, metallic, clearcoat, coat_roughness, anisotropy, sheen, subsurface, subsurface_radius, transmission, ior, dispersion, iridescence, thickness in nanometres, emission and volume. Connect a volume_absorption node with linear color and distance. IOR, dispersion, radius, film thickness, emission and volume parameters must be uniform. Mix_shader blends parameters.
- Fresnel or layer_weight drives an angular interpolation between two baked endpoints at every native surface hit. One dynamic angular basis is supported per graph. A fixed view vector bakes the response. Nonlinear functions of viewing angle are approximate. Subsurface uses a bounded random walk in closed geometry. Dispersion and thin-film interference use three RGB bands. glTF viewers may omit Agent3D-specific layers.

## CPU and Vulkan

`scene.render_photo(backend="cpu")` and `backend="gpu"` override the scene engine for one frame. Both also work in `draft.preview` with crops, passes and EXR. GPU mode uses the native renderer dependencies plus Vulkan 1.1, a Vulkan loader and modern SDK headers and glslc or glslangValidator capable of compiling GL_EXT_ray_query for Vulkan 1.2. The device must support eight compute storage buffers and enough storage buffer range for each scene buffer. The renderer reports an error if the scene exceeds these limits.

The Vulkan compute shader in `rays.comp` traces complete paths. It evaluates textures and material layers, alpha tests, direct and indirect lighting, environment and emissive sampling, shadow rays, refraction, volume events, subsurface walks, photon emission and gathering, and diagnostic passes. Each pixel retains its random stream across bounces. Shader specialization removes unused features. Persistent previews reuse static texture data, refit the BVH for transforms, and upload only the camera header for camera changes.

The CPU prepares geometry, lookup tables, light sampling distributions and the spatial index of GPU photon deposits. Shader Nodes still bake texture inputs before rendering. Floating-point differences can change individual paths, especially for masked foliage and fog. Compare multiple views and use a high-sample reference when judging image quality.

### Ray queries and GPU post-processing

The default path uses Vulkan 1.2 buffer device addresses, KHR acceleration structures, deferred host operations and KHR ray queries when available. One world-space triangle BLAS and an identity TLAS are built on the GPU. Transform edits refit both. The compute shader tests masked hits before confirming intersections. Devices without these features keep the compute BVH. Set `AGENT3D_RT=on` to require ray queries or `AGENT3D_RT=off` to force compute BVH traversal.

### Spatiotemporal denoising

The default `AGENT3D_DENOISER=svgf` runs on Vulkan. Reuse the same session for temporal accumulation. Each single-shot render starts at frame 1. `svgf_frame` counts frames since the last global reset. Individual pixels may have shorter histories.

```python
draft = scene.session()
for _ in range(8):
    result = draft.preview(backend="gpu", size=(800, 450), spp=4)
    print(result["svgf_frame"], result["file"])
```

Each frame advances the sampling seed. A centre ray projects the same surface point into the previous camera using inverse object transforms. Bilinear history taps must match the object, normal and expected depth. History is capped at 32 frames. Highlights respond faster to motion. The renderer tracks RGB means and luminance second moments separately for diffuse and specular energy. Primary glass paths use the specular channel. Four variance-guided 5×5 à trous passes use strides 1, 2, 4 and 8. Display processing follows recombination. Linear diagnostic passes describe the current noisy frame.

Changing resolution, crop, sample count, projection, lens settings, materials or lighting resets accumulation. Large camera cuts and worker restarts also reset history. Smaller camera moves and non-emissive transforms preserve compatible history. The vectors track primary surfaces. Reflections, refraction, moving shadows and thin foliage can exhibit residual noise or ghosting. The film, motion data, two histories and two spatial work buffers use roughly 192 bytes per pixel plus display output. The host still checks completion flags, prepares the photon index and reads display pixels and requested diagnostics.

Set `AGENT3D_DENOISER=vulkan` for the previous three-pass spatial filter with a fixed seed. Use `AGENT3D_DENOISER=off` to skip filtering while keeping Vulkan display processing, or `AGENT3D_DENOISER=oidn` to restore the previous denoiser. OIDN can preserve more detail at low sample counts. It transfers HDR and guides through host memory and tries HIP on AMD, CUDA on NVIDIA or SYCL on Intel, with CPU fallback. On Radeon 780M the OIDN path uses CPU because HIP produced artifacts on constant inputs.

Vulkan performs bloom, exposure, tone mapping and output packing. For configured OCIO looks the CPU bakes a 65³ logarithmic LUT once per worker. Trilinear interpolation and GPU denoising can change display values. Set `AGENT3D_GPU_POST=off` for CPU denoising and exact CPU display processing. Set environment variables before starting the worker. Single-frame GPU renders and resident GPU previews report `traversal` and `postprocess`. Linear diagnostic passes bypass these display effects.

`draft.compare_backends()` times two previews and reports display RGB and linear raw mean absolute errors, p99, ID mismatch fraction, and an amplified difference image. Wall times include startup on first use and diagnostics. The separate `gpu_fast` preview uses the earlier standalone Vulkan renderer with limited materials and no crops or passes. The WebGL viewport uses its own interactive shading.
