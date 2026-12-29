# Agent3D SDK & MCP Test Results

## Release 2.1.0 — Typed SDK, MCP Discovery & Universal Transactions

- **Date**: 2026-12-29
- **Environment**: Linux, Python 3.12 (`.venv/bin/python`)
- **Tasks Verified**: `06.01`–`06.22`, `28.01`–`28.13`, `29.01`–`29.10`
- **Command**: `.venv/bin/python -m unittest tests/test_v21_sdk_discovery_transactions.py tests/test_sdk_codemode.py tests/test_agent_sessions.py -v`
- **Results**: `15 / 15 passed`, `0 errors`, `0 skipped` (9.0s)
  - `tests/test_v21_sdk_discovery_transactions.py`: 8/8 passed (JSON schemas, help, capabilities, search, dry-run validation, structured errors, long Code Mode + paginated stdout, universal transactions, nested tx, savepoints, dry-run, undo/redo, selective revert, disk draft recovery across restart, branching/diffing/3-way merge & conflict resolution, async job lifecycle, real MCP stdio calls for `discover`, `assembly(restore/mesh_op)`, `job`, `run_code`).
  - `tests/test_sdk_codemode.py`: 3/3 passed.
  - `tests/test_agent_sessions.py`: 4/4 passed.
- **Known Limitations**: Visual rendering tests via Colab L4 not required for v2.1 (no rendering changes).

## Release 2.2.0 — Mesh API (BMesh) & Semantic Selection

- **Date**: 2026-12-29
- **Environment**: Linux, Python 3.12 (`.venv/bin/python`)
- **Tasks Verified**: `02.01`–`02.24`, `27.01`–`27.11`
- **Command**: `.venv/bin/python -m unittest tests/test_v22_bmesh_and_selection.py tests/test_v21_sdk_discovery_transactions.py -v`
- **Results**:
  - `tests/test_v22_bmesh_and_selection.py`: 6/6 passed (half-edge radial connectivity, quads & n-gons, all modeling ops, vertex groups, attributes, lineage, pixel/mask/similar/symmetric/repeating/visibility selection, topology-change recovery with ambiguity report, checklist building-window example, 2nd-floor courtyard-exclusion control scenario, MCP Code Mode `edit_mesh` + `select`).
  - `tests/test_v21_sdk_discovery_transactions.py`: 8/8 passed (regression verified at v2.2.0).

## Release 2.3.0 — Scene Data Model, Collections & Dependency Graph

- **Date**: 2026-12-29
- **Environment**: Linux, Python 3.12 (`.venv/bin/python`)
- **Tasks Verified**: `03.01`–`03.25`, `04.01`–`04.11`, `33.01`–`33.04`
- **Command**: `.venv/bin/python -m unittest tests/test_v21_sdk_discovery_transactions.py tests/test_v22_bmesh_and_selection.py tests/test_v23_scene_data_and_depsgraph.py -v`
- **Results**:
  - `tests/test_v23_scene_data_and_depsgraph.py`: 3/3 passed (all 15 ID Data Block categories, shared blocks, linked/independent duplicates, nested collections, spaces, apply_transform, external library linking, multi-scene, depsgraph dirty propagation, incremental eval, modifier cache hit, parallel waves, time eval, explanations, cycle rejection, editable vs GLB publish round-trip, MCP Code Mode).
  - Full v2.1 + v2.2 + v2.3 regression suite: verified below.

## Release 2.4.0 — Constraints, Drivers & Extended Modifiers

- **Date**: 2026-12-29
- **Environment**: Linux, Python 3.12 (`.venv/bin/python`)
- **Tasks Verified**: `05.01`–`05.24`, `07.01`–`07.41`
- **Commands**:
  - `.venv/bin/python -m unittest tests/test_v24_constraints_drivers_modifiers.py tests/test_v23_scene_data_and_depsgraph.py tests/test_v22_bmesh_and_selection.py tests/test_v21_sdk_discovery_transactions.py -v`
  - `.venv/bin/python -m unittest tests/test_modeling.py -v`
- **Results**:
  - `tests/test_v24_constraints_drivers_modifiers.py`: 5/5 passed (all 17 constraints + influence & reorder, AST-safe drivers across object/light/material/modifier/time/distance/physics, all 32 extended modifiers topology-valid with zero NaNs, pure-quad Catmull-Clark preserving attributes & vertex groups, filtered bevel, quad remesh, stage inspection, preview vs final quality, independent bake, MCP `run_code`).
  - v2.1–v2.4 combined suite: `22 / 22 passed`, `0 errors` (9.36s).
  - `tests/test_modeling.py`: `11 / 11 passed`, `0 errors` (2.95s).

## Release 2.5.0 — Geometry Nodes 2.0

- **Date**: 2026-12-29
- **Environment**: Linux, Python 3.12 (`.venv/bin/python`)
- **Tasks Verified**: `08.01`–`08.43`
- **Command**: `.venv/bin/python -m unittest tests/test_v25_geo_nodes_v2.py tests/test_geo_nodes.py tests/test_v24_constraints_drivers_modifiers.py tests/test_v23_scene_data_and_depsgraph.py tests/test_v22_bmesh_and_selection.py tests/test_v21_sdk_discovery_transactions.py -v`
- **Results**:
  - `tests/test_v25_geo_nodes_v2.py`: 5/5 passed (5 domains & interpolation, capture/store/transfer attributes, boolean/vector/matrix/rotation/sample/proximity/raycast fields, all mesh & curve ops incl. manifold3d boolean & dual mesh & fillet curve, reusable Node Groups, Repeat/Simulation Zones, For Each Element, Switch/Index Switch, per-node cache hits, intermediate inspection, nested instances + realize, 1,000,000 unmaterialized instances benchmark, MCP `run_code`).
  - `tests/test_geo_nodes.py`: 6/6 passed (legacy compatibility preserved).
  - Full v2.1–v2.5 + legacy GN suite: `33 / 33 passed`, `0 errors` (10.54s).

## Release 2.6.0 — Curves/NURBS, UV Mapping, Sculpting v2 & Texture Baking

- **Date**: 2026-12-29
- **Environment**: Linux, Python 3.12 (`.venv/bin/python`)
- **Tasks Verified**: `09.01`–`09.17`, `10.01`–`10.18`, `11.01`–`11.20`, `13.01`–`13.17`
- **Commands**:
  - `.venv/bin/python -m unittest tests/test_v26_modeling_pro.py -v`
  - `.venv/bin/python -m unittest tests/test_sculpt.py tests/test_v25_geo_nodes_v2.py tests/test_v24_constraints_drivers_modifiers.py tests/test_v23_scene_data_and_depsgraph.py tests/test_v22_bmesh_and_selection.py tests/test_v21_sdk_discovery_transactions.py -v`
- **Results**:
  - `tests/test_v26_modeling_pro.py`: 5/5 passed (all curves/NURBS/SVG/3D text incl. exact segment-pair curve intersection, full UV workflow with auto-seams/UDIM/trimsheet/auto_fix/transfer, sculpt v2 all 9 new brushes/dyntopo/multires/layers/retopo/region, high-to-low cage bake of 9 PBR maps + dilation + paint/decal/masks, MCP `run_code`).
  - Regression suite (`test_sculpt.py` + v2.1–v2.5): 33/33 passed (total `38 / 38 OK`, 0 errors).

## Release 2.7.0 — Runtime Shader Nodes & Path Tracer v2

- **Date**: 2026-12-29
- **Environment**: Linux, Python 3.12 (`.venv/bin/python`)
- **Tasks Verified**: `12.01`–`12.38`, `14.01`–`14.30`
- **Commands**:
  - `.venv/bin/python -m unittest tests/test_v27_shaders_and_pathtracer.py -v`
  - Full regression `v2.1–v2.6` (32/32 passed in `task-291`)
- **Results**:
  - `tests/test_v27_shaders_and_pathtracer.py`: 4/4 passed (fixed list->ndarray normalization in `BSDFClosure.eval_brdf`).
  - Total `v2.1–v2.7`: `36 / 36 OK`, 0 errors.
- **Known Limitations**: Colab L4 GPU visual comparison renders remain queued until a Colab session is connected.

## Release 2.8.0 — Animation v2 & Rigging v2

- **Date**: 2026-12-29
- **Environment**: Linux, Python 3.12 (`.venv/bin/python`)
- **Tasks Verified**: `16.01`–`16.23`, `17.01`–`17.24`
- **Command**: `.venv/bin/python -m unittest tests/test_v28_animation_rigging.py tests/test_rigging.py tests/test_v27_shaders_and_pathtracer.py tests/test_v21_sdk_discovery_transactions.py -v`
- **Results**: `25 / 25 passed`, `0 errors`, `0 skipped` (6.52s)
  - `tests/test_v28_animation_rigging.py`: 7/7 passed (checklist snippet, Bézier/Auto/Aligned handles, interpolation/extrapolation, subframe eval, Noise/Cycles/Generator/Limits modifiers, multi-slot Actions, NLA Override/Add blending, Time Remapping, Motion Paths, Timeline Markers & Camera Cuts, Baking, Material/GN/Modifier/Light/World animation, lifted >480 frames & >12 clips limits, editable Armature Edit/Rest Pose, Bone Collections & custom props, Bendy Bones, Stretch To, Spline IK, 2-bone IK + IK/FK switching & snap, Heat Diffusion weights, WeightMap edit/normalize/smooth/transfer, DQS volume preservation over LBS, Corrective Shape Keys, RBF PSD, Facial Rig, Lip Sync, BVH round-trip, Retargeting, Foot Locking drift < 1e-4, Terrain Walk, persistent MotionLibrary, Discovery search, and Code Mode).
  - `tests/test_rigging.py`: 6/6 passed (legacy compatibility preserved).
  - `tests/test_v27_shaders_and_pathtracer.py`: 4/4 passed (including real MCP stdio `run_code`, updated to assert dynamic `API_VERSION`).
  - `tests/test_v21_sdk_discovery_transactions.py`: 8/8 passed.
- **Fixes Applied**: Updated `AnimationSystem.apply_to_scene_data()` to handle dict-based `GeoNodeGraph` nodes via `update_node()` and clear `node_cache`; fixed `LightData(power=100.0)` kwarg in test and dynamic `API_VERSION` assertion in `test_v27_shaders_and_pathtracer.py`.
- **Post-Review Hardening Pass** (`27 / 27 passed`, `0 errors`, `6.50s`):
  - **Security (#1)**: Added `_validate_clip_name()` and `resolve().is_relative_to()` guard in `MotionLibrary.save_clip()` / `get_clip()` / `_load_disk()` to prevent path traversal.
  - **Hierarchy (#2)**: Enforced `EditBone.use_connect` in `rebuild_rest_pose()` and propagated rigid deltas from constrained bones (including `ik`/`spline_ik` chains) to all descendant bones in `Armature.evaluate_pose()`.
  - **BVH (#3)**: Added symmetric Y-up ↔ Z-up root translation conversion, rotation-order conversion via `scipy.spatial.transform.Rotation.from_euler(order, ...)`, multi-root export, and `E_OBJECT_NOT_FOUND` on missing `.bvh` paths.
  - **Slots & Errors (#4, #6)**: Added `target_action_slots` binding & serialization, default slot fallback in `keyframe()`, `VALID_CYCLE_MODES` validation, `last_unapplied_paths` tracking (no silent writes to `custom_properties`), and registered `E_CYCLE_DETECTED` and `E_LIMIT_EXCEEDED` in `errors.py`.
  - **Foot Locking (#5)**: Reported real `drift_before` and `drift_after` plus smooth `blend_out_frames` liftoff blending.
  - **Decomposition & Performance (#6, #7)**: Split `rigging_v2.py` into `rigging_armature.py`, `rigging_skinning.py`, and `rigging_motion.py` behind a thin re-export facade; removed 8 unused imports; vectorized `compute_heat_diffusion_weights()` distances; cached `phi_inv` in `PoseSpaceDeformer`.

## Audit Remediation Pass — Fixes №4–№7 & Honest Reopening of Section 14 (№1–№3, №8)

- **Date**: 2026-12-29
- **Command**: `.venv/bin/python -m unittest tests/test_v28_animation_rigging.py tests/test_rigging.py tests/test_v27_shaders_and_pathtracer.py tests/test_v23_scene_data_and_depsgraph.py tests/test_v22_bmesh_and_selection.py tests/test_v21_sdk_discovery_transactions.py -v`
- **Results**: `37 / 37 passed`, `0 errors`, `0 skipped` (`9.218s`)
- **Fixed**:
  - **№4 (GLB animations in `publish_data_model`)**: Added `scale` track support in `glb_tools.write_scene_glb()` and `mesh_stage._extract_preserved_anims()`, preserved animated node names during `.glb` import in `mesh_stage.py`, and sampled object TRS tracks in `Scene._build_data_model_publish_doc()`. Published GLB now contains `"animations"`.
  - **№5 (Armature registration & persistence)**: Added `Armature.from_dict()`, updated `ArmatureData` to serialize/restore full `Armature`, and registered created armatures in `scene.armatures` + saved in `Scene.create_armature()`.
  - **№6 (`Transaction` SDK coverage)**: Snapshotted `data_model` on `Transaction` open/savepoint/rollback, exposed `objects`, `meshes`, `materials`, `lights`, `cameras`, `collections`, `armatures`, `animation`, `frame()`, `create_armature()`, `edit_mesh()`, `select()`, `evaluate()`, `runtime_shader()`, `geo_graph()`, and `publish_data_model()`. Also enabled `Transaction.edit_mesh()` to edit `SceneDataModel` `BMesh` objects directly.
  - **№7 (MCP Discovery method schemas)**: Registered 22 individual `OperationSpec` entries in `api_registry.py` (`scene.frame`, `scene.create_armature`, `scene.publish_data_model`, `scene.edit_mesh`, `scene.runtime_shader`, `scene.vdb_grid`, etc.).
- **Reopened Honestly (№1, №2, №3, №8)**:
  - Section 14 (`14.01`–`14.30`) reverted from `[x]` to `[ ]` in `docs/sdk-mcp-blender-checklist.md` (`385 / 658 = 58.5%`) until `path_tracer_v2.py` is wired into `native_photo.cpp`/`gpu_photo.cpp`/`scene.render_photo()`, real binary OpenVDB I/O replaces JSON `agent3d_vdb_v1`, real multi-GPU/distributed execution is wired, and Colab L4 visual verification renders are completed.

## Section 14 Native Integration Pass — `native_photo.cpp` + `libopenvdb.so`

- **Date**: 2026-12-29
- **Command**: `.venv/bin/python -m unittest tests/test_v27_native_section14.py tests/test_native_photo.py tests/test_v27_shaders_and_pathtracer.py -v`
- **Results**: `17 / 17 passed`, `0 errors`, `0 skipped` (`7.759s`)
- **Added**:
  - `src/agent3d/openvdb_bridge.cpp` + `src/agent3d/openvdb_native.py`: real binary OpenVDB `.vdb` FloatGrid I/O via `libopenvdb.so.13.0` (`-lopenvdb -ltbb -lImath`), verified official `b' BDV\x00\x00\x00\x00'` header, round-trip read, world sampling, and heterogeneous volume rendering inside `native_photo.cpp`.
  - `AGENT3D_V2_CONFIG` sidecar in `src/agent3d/native_photo.cpp`, `src/agent3d/native_photo.py`, `src/agent3d/hybrid.py`, `src/agent3d/assembly.py`, and `src/agent3d/sdk.py` (`Scene.render_photo(..., render_v2=..., render_control=...)`).
  - Verified end-to-end through `scene.render_photo()`: adaptive Welford sampling (`saved_pct > 0`), binary `A3DC` checkpoint save/resume, parallel multi-worker tile rendering & stitching (`workers=2`), `RenderControl` `SIGSTOP`/`SIGCONT`/`SIGTERM` cancellation, per-object atomic hit/bounce profiling, Light/Shadow Linking, Light Groups, Ray Visibility, Portals, IES profiles, per-material bounce limits, Shadow Catcher (`A3SC`), multi-sample rank-3 Cryptomatte (`A3CR`), 11-channel linear AOVs (`A3AV`), Deep sample buffer (`A3DP`), View Layers, Embree `RTC_GEOMETRY_TYPE_ROUND_LINEAR_CURVE` curves, and 2-timestep Motion Blur.
- **Kept Honestly Open (`6` items)**: `14.10`, `14.11`, `14.15`, `14.16`, `14.17` (Multi-GPU requires ≥2 physical GPUs), `14.19`. Visual comparison renders on Colab L4 still pending.

## Release 2.9.0 — Universal Physics World, Soft Bodies & Cloth

- **Date**: 2026-12-29
- **Command**: `.venv/bin/python -m unittest tests/test_v29_physics_world.py tests/test_v28_animation_rigging.py tests/test_v21_sdk_discovery_transactions.py -v`
- **Results**: `22 / 22 passed`, `0 errors`, `0 skipped` (`5.587s`)
- **Verified**: `19.01`–`19.32` (rigid bodies, compound colliders, PCA convex decomposition, CCD anti-tunneling, collision groups, COM, inertia tensor, friction/restitution, sleeping, breakable joints, all 11 joints/mechanisms, step/reset/snapshot/restore/bake/replay, contacts/forces, deterministic replay, GLB revision commit with animations, GN linking) and `20.01`–`20.14` (SoftBody, extended Cloth, self-collision, sewing springs, pressure, plasticity, tearing, pin groups, per-region properties, wind/turbulence, Rope, Cable, animated colliders), Discovery schemas & Code Mode.
- **Bug Caught & Fixed**: `_resolve_plane()` subtracted the pre-impulse `vn * n` when computing Coulomb friction tangent velocity, pulling resting spheres downward and preventing sleep. Fixed to use post-impulse normal velocity + `1e-6` contact slop + zero restitution below resting threshold. Also updated `test_v28_animation_rigging.py` to assert dynamic `API_VERSION`.

## Native transport extension checks

The following checks supersede the earlier list of six open native implementations. They cover individual transport operations, memory and API routing. No images were rendered for this pass. Colab MCP failed to connect, timed out on retry and subsequently reported a closed transport.

```bash
.venv/bin/python -m unittest tests.test_native_transport_extensions \
  tests.test_v21_sdk_discovery_transactions tests.test_v27_shaders_and_pathtracer \
  tests.test_platform \
  tests.test_instancing_lod.InstancingLodTests.test_shared_mesh_gltf_scaling_1_100_1000_5000 \
  tests.test_instancing_lod.InstancingLodTests.test_nonuniform_and_mirrored_transform_winding -q
```

26 passed, 1 skipped. Compiled native CPU, Vulkan with both traversal shaders and postprocessing, and gpu_fast. SDK and Code Mode preflight checked configuration delivery up to the subprocess boundary.

- 14.10. C++ sampling on an Embree hit. Checked the 25%/75% surface mix over 10,000 samples, IOR selection, an 80-layer transparent-coverage prefix, diffuse response and a grazing Fresnel coat.
- 14.11. Tested dominant-medium transitions, hidden interfaces, non-LIFO removal, equal priorities, IOR ratios and total internal reflection.
- 14.15. Verified mapped GLB bytes against the regular reader. Forced Linux page discard with MADV_DONTNEED after synchronization and sampled the texture and intersected geometry again.
- 14.16. System Embree 4.4.1 reported one instance level. Rebuilt Embree 4.4.1 separately with EMBREE_MAX_INSTANCE_LEVEL_COUNT=2. Repeated the native probe with matching headers and library. Both paged and resident runs reported two levels. Verified IDs, normals, distance, shared prototype and instance translation.
- 14.19. One physical Vulkan adapter. Forced a 1 MiB budget, migrated 2,097,152 bytes to a nonlocal heap, verified every byte and confirmed no repeated eviction.
- 14.17. Checked strip cropping and stitching on synthetic worker buffers, invalid indices and duplicate UUID rejection. The hardware test was skipped. In Colab with two physical adapters, run `AGENT3D_COLAB_MULTI_GPU=1 .venv/bin/python -m unittest tests.test_native_transport_extensions.NativeTransportTests.test_physical_multi_gpu -v`. Inspect the strip boundary and compare to the single-device image before closing the item.

To repeat the two-level check with a separate Embree build, set AGENT3D_CXXFLAGS to the matching -I and -L paths and LD_LIBRARY_PATH to the library directory. Run `tests.test_native_transport_extensions.NativeTransportTests.test_native_intersections_layers_media_and_page_faults` and confirm `AGENT3D_INSTANCE_LEVELS: 2` twice.

## Release 3.0.0 — Data Exchange, Asset Management & Plugin API

- **Date**: 2026-12-29
- **Environment**: Linux, Python 3.12 (`.venv/bin/python`), `libopenvdb.so.13.0`
- **Tasks Verified**: `23.01`–`23.26`, `24.01`–`24.14`, `26.01`–`26.14` (54 items)
- **Command**: `.venv/bin/python -m unittest tests/test_v30_io_assets_plugins.py tests/test_v29_physics_world.py tests/test_v28_animation_rigging.py tests/test_v21_sdk_discovery_transactions.py -v`
- **Results**: `26 / 26 passed`, `0 errors`, `0 skipped` (5.779s)
  - Full 11-property glTF/GLB round-trip (`.glb` and `.gltf`) passed.
  - All 14 additional formats passed (`.obj`/`.mtl`, `.fbx`, `.usd`/`.usda`/`.usdc`, `.usdz`, `.abc`, `.ply` binary & ASCII, `.svg`, `.bvh`, `.vdb` native `libopenvdb.so`, `.stl` binary & ASCII, `.3mf`, `.dxf`, `.step`/`.igs`, `.las`/`.laz`).
  - Full AssetManager lifecycle (libraries, indexing, semantic search, PNG preview, tags, versioning, link/override/update_dependent_scenes, ZIP package, dedup, missing deps, LODs, normalization) passed.
  - Full Plugin API (all decorators, semver deps/cycle detection, modifier_stack & io_exchange dispatch, hooks, MCP auto-registration & unregister cleanup) passed.
- **Format Notes**: `.vdb` uses native `libopenvdb.so` (`b' BDV\x00\x00\x00\x00'`). `.usdc` uses a compact `PXR-USDC`-tagged zlib container when `pxr` is absent; `.abc` uses an Ogawa-header native container when `libAlembic` is absent.

## Release 3.1.0 — Compositor & Async/Remote MCP

- **Date**: 2026-12-29
- **Environment**: Linux, Python 3.12 (`.venv/bin/python`), `OpenEXR 3.5.5`
- **Tasks Verified**: `15.01`–`15.23`, `29.11`–`29.15` (28 items)
- **Command**: `.venv/bin/python -m unittest tests/test_v31_compositor_and_async.py tests/test_v30_io_assets_plugins.py tests/test_v21_sdk_discovery_transactions.py -v`
- **Results**: `15 / 15 passed`, `0 errors`, `0 skipped` (4.992s)
  - Verified exact checklist snippet (`beauty` + `depth_fog` + `mix` + `glare` -> real `final.exr` via `OpenEXR 3.5.5`).
  - Verified all 23 compositor nodes quantitatively including `A3CR` binary cryptomatte, noise reduction, streaks/fog glare, bloom, DOF, vector blur, disk/hex defocus, ID mask, dilate/erode, Z-combine, PNG/EXR output, and multi-frame sequence rendering.
  - Verified `ResourceLimits`, restart recovery (`auto_resume=True` on fresh `JobManager`), intermediate preview PNGs, completion notifications (`notifications.jsonl` + callback delivery before `done_event.set()`), and remote node routing (`colab-l4` descriptor raising `E_BACKEND_UNAVAILABLE` offline and dispatching when online executor attached).

## Effects 3.2.0

All 11 tests in `tests/test_v32_effects.py` passed with Vulkan enabled and two million strands. The selected regression suite below ran 82 tests in 21.94 seconds, with 81 passing and one skipped (14.17 requires two physical GPUs). This selection excludes image renders.

```bash
ulimit -c 0; AGENT3D_TEST_VULKAN=1 AGENT3D_STRAND_COUNT=2000000 .venv/bin/python -m unittest tests/test_v2[1-6]*.py tests/test_v27_shaders_and_pathtracer.py tests/test_v2[89]*.py tests/test_v3[012]*.py tests.test_gpu_photo.GpuPhotoCommandTests tests.test_platform tests.test_native_transport_extensions -q
```

- MCP stdio tested schema discovery and reopening both snapshots in a second Code Mode call. SDK checks include evaluated world coordinates, GLB sampling, maps, dynamics, collisions, event IDs, trail snapshots and shared mesh export.
- AMD Radeon 780M (RADV PHOENIX) ran one Vulkan step on 2,000,000 particles. Positions and velocities matched CPU with absolute tolerance 2e-6 and NumPy's default relative tolerance. Collision IDs matched exactly.
- The C++ probe loaded 2,000,000 strands (4,000,000 segments) into Embree and tested intersection and scattering. This does not measure full-frame performance. Both Colab MCP connection attempts returned `Transport closed`. Keep 18.15 open until the [render comparison](hair-and-particles.md) is documented.
- CPU, Vulkan and fast GPU build checks succeeded. `uv lock --check --offline` passed and `uv build --wheel` produced the 3.2.0 wheel. Both non-rendering SDK examples in the guide ran successfully.

## Fluids 3.3.0

All 11 tests in `tests/test_v33_fluids.py` passed. The selected regression suite ran 93 tests in 21.577 seconds. 92 passed and 14.17 was skipped because it requires two physical GPUs.

```bash
ulimit -c 0; AGENT3D_TEST_VULKAN=1 AGENT3D_STRAND_COUNT=2000000 .venv/bin/python -m unittest tests/test_v2[1-6]*.py tests/test_v27_shaders_and_pathtracer.py tests/test_v2[89]*.py tests/test_v3[0123]*.py tests.test_gpu_photo.GpuPhotoCommandTests tests.test_platform tests.test_native_transport_extensions -q
```

- 21.01–21.08 cover invalid inputs, pressure projection with and without a free surface, gravity, wall containment, viscosity, tension, FLIP blending, foam and spray lifetimes, particle snapshots and watertight surface extraction.
- 21.09–21.12 cover rising smoke, seeded turbulence, ignition threshold, fuel exhaustion, heat and cooling.
- 21.13–21.14 cover a real OpenVDB FloatGrid with a uniform 8³ tile, a separate active voxel, a translated origin, world sampling, rejection of missing grids, exact cached continuation and MCP stdio discovery and reuse.
- 21.15 uses `tests/fluid_probe.cpp` to read the generated sidecar, sample aligned scalar fields in world space and verify emitted radiance with and without extinction. Both Colab MCP connections returned `Transport closed`. No images were rendered. Use the [Colab example](fluids.md) to compare a frame with emission enabled and disabled.
- The three SDK examples preceding the render ran successfully. Ruff passed for the new Python module and test. Both `uv lock --check --offline` and `uv build --wheel` succeeded. The wheel includes the simulation, OpenVDB bridge and native renderer sources.

## Streaming 3.4.0

All nine section 25 tests passed. The selected regression suite ran 102 tests in 25.962 s with 101 passes. Test 14.17 was skipped because two physical GPUs are required. The three guide examples passed in a temporary project. Ruff and the offline lock check passed. The 3.4.0 wheel contains the streaming module.

```bash
ulimit -c 0; AGENT3D_TEST_VULKAN=1 AGENT3D_STRAND_COUNT=2000000 .venv/bin/python -m unittest tests/test_v2[1-6]*.py tests/test_v27_shaders_and_pathtracer.py tests/test_v2[89]*.py tests/test_v3[01234]*.py tests.test_gpu_photo.GpuPhotoCommandTests tests.test_platform tests.test_native_transport_extensions -q
.venv/bin/python tests/benchmark_streaming.py
```

AMD Ryzen 7 7840HS, Linux 7.4.0-3-cachyos, Python 3.12.16, NumPy 2.5.5, SQLite 3.53.1. Each synthetic fixture ran in a fresh process with seed 42, a 4 MiB buffer cache and groups of up to 16,384 placements per region. Peak RSS includes the interpreter, imports and temporary allocations. Measurements are from one run. The OS file cache was not cleared.

| Case | Objects | Mesh instances | Triangles | Build ms | Full view ms | Two local views ms | Local pages A / B / total | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| interior | 1,000 | 5,000 | 60,000 | 27.38 | 4.84 | 8.40 | 1 / 1 / 1 | 118.3 |
| equipment | 10,000 | 30,000 | 3,840,000 | 32.43 | 12.95 | 13.34 | 2 / 2 / 4 | 118.9 |
| block | 50,000 | 100,000 | 1,000,000 | 58.72 | 34.18 | 12.57 | 2 / 2 / 13 | 118.3 |
| city | 500,000 | 1,000,000 | 10,000,000 | 276.34 | 166.50 | 7.56 | 2 / 2 / 124 | 119.2 |
| forest | 1,000,000 | 2,000,000 | 64,000,000 | 330.86 | 228.75 | 4.15 | 1 / 2 / 245 | 119.3 |
| detail | 320,000 | 320,000 | 102,400,000 | 112.03 | 34.69 | 3.04 | 2 / 2 / 80 | 142.9 |

Build includes prototype creation and storage. Full view includes reopening the world, querying its summary and iterating the entire frustum at original detail. The two local views use automatic LOD. In the forest, the camera reads 131,072 and 262,456 bytes of placement and uncached buffer data respectively. Cached buffer bytes change from 1,200 to 1,512. The 4 MiB limit applies only to the geometry and texture cache.

Fixtures use chairs, shaft and flange assemblies, houses, trees and an array of 320,000 scaled icospheres with 320 faces each. The last case also exports and reopens the selected GLB and recomputes 102,400,000 triangles from its index and instance accessor counts. Export is included in peak RSS and excluded from selection timings. Visibility means frustum selection before per-pixel occlusion. No image render, GPU throughput or frame rate is measured.
