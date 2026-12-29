# Changelog

All notable changes to Agent3D are documented in this file.

## [3.4.0]

- Added [large world streaming](docs/streaming.md) through `scene.streaming()` in the SDK and MCP Code Mode. SQLite spatial pages support independent region edits, revision checks and consistent reads.
- Added nested instances, shared geometry, screen-space LOD, page proxies, frustum and explicit occluder tests, and an LRU cache for geometry and PNG mip levels.
- Added camera-relative GLB export and incremental region builds using `EXT_mesh_gpu_instancing`. See [six scale benchmarks](docs/sdk-mcp-test-results.md#streaming-340).

## [3.3.0]

- Added [fluid simulation](docs/fluids.md) through `scene.fluid()` in the SDK and MCP Code Mode. Liquid domains support FLIP/PIC transfer, viscosity, surface tension, surface extraction and secondary foam and spray.
- Added CPU gas advection, buoyancy, turbulent flow, ignition, fuel consumption, smoke and heat. Named snapshots and frame caches preserve simulation and random state.
- Added named scalar OpenVDB import and export. The wheel includes the native bridge. Reads now expand active tiles, reject unsupported transforms and report missing named grids.
- Connected density and emission fields to the native CPU integrator. Image verification is pending Colab L4 access.

## [3.2.0]

- Added `scene.hair()` and `scene.particles()` to the SDK and MCP Code Mode with discoverable schemas and resumable project snapshots.
- Added guide interpolation, mapped fur, grooming, strand dynamics, feathers and fibers. The native CPU renderer reads tapered Embree strands with tangent-based shading.
- Added particle emitters, fields, boids, collisions, lifecycle events, trails, GLB instances and Vulkan integration.
- Full-frame performance at two million strands awaits Colab L4 verification. See the [effects guide](docs/hair-and-particles.md).

## [3.1.0] - 2026-12-29

### Added
- **Programmable Compositor Node Graph (`src/agent3d/compositor.py`)**: Float32 DAG `CompositorGraph` and fluent `scene.compositor` namespace implementing all 23 nodes (`render_layer`, `alpha_over`, `mix` with 10 blend modes, `color_balance`, `rgb_curves`, `hue_saturation`, `exposure`, `glare` fog glow & streaks, `bloom`, `lens_distortion`, `chromatic_aberration`, `depth_of_field`, `vector_blur`, `defocus` disk/hex, `denoise`, `cryptomatte_select` supporting `A3CR` binary buffers, `id_mask`, `dilate_erode`, `bilateral_blur`, `z_combine`, `depth_fog`, `output` with real OpenEXR/PNG/NPY writers, and `render_sequence`).
- **Async & Remote MCP Job Extensions (`src/agent3d/jobs.py`)**: Added `ResourceLimits` (`max_cpu_threads`, `max_gpu_memory_mb`, `max_ram_mb`), automatic restart recovery for persisted action jobs (`auto_resume=True`), intermediate preview snapshots (`update_preview`/`preview`), completion notifications (`on_complete`, `notifications.jsonl`, fixed delivery ordering before `done_event.set()`), and `RemoteNodeRegistry` including the Google Colab L4 descriptor.
- **SDK, Transaction & Registry Integration**: Added `Scene.compositor`, `Transaction.compositor`, `render_async(..., limits=, node=, on_complete=)`, and registered `scene.compositor` and `job.remote_nodes` in `api_registry.py`.

## [3.0.0] - 2026-12-29

### Added
- **Unified Multi-Format Data Exchange (`src/agent3d/io_exchange.py`)**: `ExchangeScene` IR plus writers and readers for glTF/GLB (11-property round-trip: hierarchies, PBR materials, embedded PNG textures, multi-UV, TRS animations, skeletons/skins, morph targets, `EXT_mesh_gpu_instancing`, cameras, `KHR_lights_punctual`, custom attributes), OBJ+MTL, FBX 7.4 ASCII, USD/USDA/USDC, USDZ (`ZIP_STORED`), Alembic (`.abc`), PLY (ASCII & binary), SVG, BVH (via `rigging_motion`), OpenVDB (via native `libopenvdb.so`), STL (binary & ASCII), 3MF (OPC ZIP XML), DXF, STEP (ISO-10303-21) & IGES (80-column), and LAS/LAZ (ASPRS LAS 1.2 binary + zlib). Note: `.usdc` uses a compact `PXR-USDC`-tagged zlib container when `pxr` is absent; `.abc` uses an Ogawa-header native container when `libAlembic` is absent.
- **Asset Management (`src/agent3d/asset_manager.py`)**: Custom libraries, directory indexing, semantic search with synonym expansion & filters, software-rendered PNG previews, metadata & tags, immutable versioning with SHA-256 dedup, linked assets, library overrides preserved across `update_dependent_scenes()`, ZIP project packaging with SHA-256 manifest, geometry/texture dedup, missing dependency resolution, vertex-clustering LOD generation, and `normalize_mesh()` (units, axis, origin).
- **Plugin API (`src/agent3d/plugins.py`)**: `PluginManifest` with semver validation & topological dependency cycle detection, `PluginRegistry`, decorators (`operation`, `geometry_generator`, `modifier`, `geo_node`, `shader_node`, `importer`, `exporter`, `physics_solver`, `validator`, `render_pass`, `event_handler`, `before_eval`, `after_eval`, `before_render`, `after_render`), modifier stack & IO dispatch, depsgraph/render hook firing, and auto-MCP registration via `api_registry.register_operation`/`unregister_operation`.

## [2.9.0] - 2026-12-29

### Added
- **Universal Physics World (`src/agent3d/physics_world.py`)**: `PhysicsWorld`, `RigidBody`, `ColliderShape` (`box`, `sphere`, `capsule`, `plane`, `convex_hull`, `compound`), PCA `convex_decomposition()`, `CollisionFilter`, analytical 3×3 inertia tensors, center of mass, friction/restitution, swept CCD sub-stepping, resting sleep/wake stabilization, breakable joints & mechanisms (`fixed`, `hinge`, `slider`, `ball_socket`, `piston`, `spring`, `generic_6dof`, `motor`, `gear`, `servo`, `pid`), `step`/`simulate`/`reset`/`snapshot`/`restore`/`bake`/`replay`/`get_contacts`/`apply_force`/`apply_impulse`/`get_forces`, `commit()` into GLB revisions with animations, and Geometry Nodes linking.
- **Soft Bodies, Extended Cloth, Rope & Cable (`src/agent3d/soft_body.py`)**: XPBD `ClothSimulation` (self-collision via `cKDTree`, sewing springs, pressure, plasticity, tearing, static/animated pin groups, per-region properties, wind & curl turbulence), `SoftBody` (volume-pressure preservation), `RopeSimulation`, `CableSimulation`, and `AnimatedCollider` (sphere/box/plane).
- **SDK, Transaction & Registry Integration**: Added `Scene.physics` and `Transaction.physics`, and registered `physics.world`, `scene.physics.soft_body`, `scene.physics.cloth`, `scene.physics.rope`, and `scene.physics.cable` in `api_registry.py`.

## [2.8.0] - 2026-12-29

### Added
- **Animation Engine v2 (`src/agent3d/animation_v2.py`)**: Arbitrary numeric property animation, `FCurve` with exact Newton-Raphson cubic Bézier handles (`AUTO`, `AUTO_CLAMPED`, `ALIGNED`, `VECTOR`, `FREE`), interpolation (`CONSTANT`, `LINEAR`, `BEZIER`, `EASE_IN`, `EASE_OUT`, `EASE_IN_OUT`), extrapolation (`CONSTANT`, `LINEAR`), F-Curve Modifiers (`noise`, `cycles` with `NONE`/`REPEAT`/`REPEAT_OFFSET`/`MIRROR`, `generator`, `limits`), multi-slot `Action`/`ActionSlot`, `NLAStack`/`NLATrack`/`NLAStrip` (`REPLACE`, `ADD`, `SUBTRACT`, `MULTIPLY`), `TimeRemapping`, `TimelineMarker` & Camera Cuts, `compute_motion_path`, subframe evaluation, `bake_action`, multi-target evaluation (object, material, geo_nodes, modifier, light, world, camera), and lifted limits (`ANIMATION_MAX_FRAMES = 10_000_000`, `ANIMATION_MAX_CLIPS = 10_000`).
- **Rigging & Character Engine v2 (`src/agent3d/rigging_v2.py`)**: Editable `Armature` with `edit_mode()` / Rest Pose, `BoneCollection`, custom bone properties, `evaluate_bendy_bone`, full `BoneConstraint` solver (`copy_*`, `limit_*`, `damped_track`, `track_to`, `locked_track`, `ik`, `spline_ik`, `stretch_to`, `floor`, `child_of`, `clamp_to`), IK/FK switching (`snap_ik_to_fk`/`snap_fk_to_ik`), Dual Quaternion Skinning (`skin_mesh_dual_quaternion`) with antipodal alignment, Heat Diffusion Weighting (`compute_heat_diffusion_weights`), `WeightMap` (`set`/`get`/`add`/`remove`/`normalize`/`smooth`/`transfer_to`), `CorrectiveShapeKey`, RBF `PoseSpaceDeformer`, `FacialRig`, `LipSyncGenerator`, BVH import/export (`import_bvh`/`export_bvh`), `retarget_action`, `detect_foot_contacts`/`apply_foot_locking`, `generate_terrain_walk`, and disk-persistent `MotionLibrary`.
- **SDK, SceneData & Registry Integration**: Added `Scene.frame()`, `Scene.animation`, `Scene.create_armature()`, `Scene.import_bvh()`, `Scene.motion_library()`, `Scene.facial_rig()`, `Scene.lip_sync()`, `SceneObject.keyframe()`, `SceneObject.fcurve()`, lifted legacy frame/clip caps in `animate.py`, `animate_native.py`, and `rigging.py`, and registered `animation.v2` and `rigging.v2` in `api_registry.py`.
- **Native Section 14 Integration & OpenVDB Bridge**: Added `src/agent3d/openvdb_bridge.cpp` + `src/agent3d/openvdb_native.py` (`libopenvdb.so` binary `.vdb` FloatGrid I/O), wired `AGENT3D_V2_CONFIG` sidecar into `native_photo.cpp`, `native_photo.py`, `hybrid.py`, `assembly.py`, and `Scene.render_photo(..., render_v2=..., render_control=...)` (24/30 Section 14 items verified end-to-end natively; `14.10`, `14.11`, `14.15`, `14.16`, `14.17`, `14.19` remain open).

## [2.7.0] - 2026-12-29

### Added
- **Runtime Shader Nodes (`src/agent3d/shader_runtime.py`)**: Ray-hit `RuntimeShaderGraph` evaluator, `HitContext`, all BSDF closures (`diffuse`, `glossy`, `glass`, `refraction`, `transparent`, `translucent`, `hair`, `principled_volume`, `volume_scatter`, `holdout`, `background`), `mix_shader`/`add_shader`, `light_path`/`light_falloff`, procedural textures (`brick`, `magic`, `white_noise`, `gabor`, `noise` fbm/multifractal/ridged, `voronoi` f1/f2/smooth_f1/distance_to_edge, `4d noise`, `environment`, `sky`, `animated`, `image_sequence`, `udim`, `attribute`, `vertex_color`, `pointiness`, `ao`), `ShaderNodeGroup`, true/vector/adaptive microdisplacement, `runtime_bump`, `parallax_mapping`, and mip-derivative filtered texture sampling.
- **Path Tracer v2 (`src/agent3d/path_tracer_v2.py`)**: `importance_sample_bsdf`, `mis_weight`, `LightLinkingTable`, `LightGroupBuffers`, `RayVisibility`, `LightPortal`, `IESProfile` (LM-63 parser + bilinear eval), `MaterialPathFilter`, `MultilayerBSDF`, `NestedDielectricStack`, `AdaptiveSampler`, `ProgressiveRenderState` (checkpoint save/load), `OutOfCoreCache` (LRU VRAM budget), `MultiLevelTLAS`, `MultiGPUScheduler`, `DistributedRenderCoordinator`, `RenderControl`, `RenderProfiler`, `DeformationMotionBlur`, `VDBGrid` + `march_heterogeneous_volume`, `CurveRayIntersector`, `MultiSampleCryptomatte`, `CustomAOVRegistry`, `ViewLayer`, `ShadowCatcherPass`, and `DeepImageBuffer`.
- **SDK & Registry Integration**: Added `Scene.runtime_shader()`, `Scene.vdb_grid()`, registered `shader.runtime` and `render.pipeline_v2` in `api_registry.py`. Existing `shaders.py` and `native_photo.py` remain untouched.

## [2.6.0] - 2026-12-29

### Added
- **Curves, Splines, NURBS, SVG Import & 3D Text (`src/agent3d/curves.py`)**: `BezierSpline` with editable handles, `BSpline`, `NURBSCurve`, `NURBSSurface` (pure-quad BMesh export), `CatmullRomSpline`, closed splines, variable radius, tilt/twist, `bevel_profile`, `sweep`, `loft_curves`, `revolve`, `deform_mesh`, `trim`, exact segment-pair refined `intersect_curves`, uniform arc-length resampling, `import_svg`, and extruded `text_3d`.
- **UV Mapping & Analysis (`src/agent3d/uv_tools.py`)**: `UVManager` with corner UVs, multi-UV channels, seams, ABF/conformal/Smart UV project (auto-seaming island boundaries), island discovery, shelf packing, average scale, stretch minimization, pin/unpin, stitch/weld, texel density, UDIM tiles, trimsheets, `analyze()`, `auto_fix()`, and `transfer_uv()`.
- **Sculpting & Retopology v2 (`src/agent3d/sculpt_v2.py`)**: `SculptSession` with Dynamic Topology, Multiresolution sculpting, Face Sets, Auto-Masking, 9 advanced brushes (`boundary`, `elastic_deform`, `pose`, `cloth`, `clay_strips`, `layer`, `multiplane_scrape`, `texture`, `alpha`), Sculpt Layers, curve-guided detailing, local adaptive & quad remeshing with guides/edge-flow preservation, and semantic region sculpting. Legacy `sculpt.py` remains untouched.
- **Texture Baking & Painting (`src/agent3d/baking.py`)**: `TextureBaker` (high-poly to low-poly cage bake for `normal`, `ao`, `curvature`, `thickness`, `position`, `material_id`, `displacement`, `emission`, `lightmap` + morphological dilation padding + PBR PNG export), `TexturePainter` (brush stroke, image projection, rotated RGBA decals), and `generate_procedural_mask()` (`curvature`, `height`, `wear`, `dirt`).
- **SDK & API Registry Integration**: Added `Scene.curve_bezier()`, `curve_nurbs()`, `import_svg()`, `text_3d()`, `uv()`, `sculpt_session()`, `baker()`, and registered `curves.create`, `uv.unwrap`, `sculpt.v2`, `baking.bake` in `api_registry.py`.

## [2.5.0] - 2026-12-29

### Added
- **Geometry Nodes 2.0 Engine (`src/agent3d/geo_nodes_v2.py`)**:
  - Configurable large-scale limits (`max_nodes=4096`, `max_graphs=1024`, `max_points=5_000_000`, `max_instances=10_000_000`, `max_repeat_iterations=1000`).
  - `GeometrySet`, `CurveGeo`, `PointsGeo`, and compact `InstanceSet` (float32/int32 NumPy arrays supporting 1M+ unmaterialized & nested instances).
  - All 5 domains (`point`, `edge`, `face`, `corner`, `instance`) with topological/spatial domain interpolation and Named/Capture/Store/Transfer attributes (`cKDTree`).
  - Vectorized field math: `boolean_field`, `vector_math`, `matrix_op`, `rotation_op`, `sample_index`, `sample_nearest`, `geometry_proximity`, and vectorized Möller–Trumbore `raycast_geometry`.
  - Geometry nodes: `extrude_mesh`, `mesh_boolean` (`manifold3d`), `delete_geometry`, `separate_geometry`, `merge_by_distance`, `dual_mesh`, `triangulate`, `scale_elements`, `mesh_to_curve`, `curve_to_points`, `resample_curve`, `trim_curve`, `fillet_curve`, `convex_hull`, `bounding_box`, `instance_on_points`, `realize_instances`.
  - Graph features: reusable `GeoNodeGroup` with typed input/output interfaces, `repeat_zone`, `simulation_zone` with frame-persistent state, `for_each_element`, `switch`, `index_switch`, per-node signature caching, and `inspect_node()`.
- **SDK & API Registry Integration**: Added `Scene.create_node_group()`, `Scene.geo_graph()`, registered `geo_nodes.v2` and updated `geo_nodes` backend limits in `api_registry.py`. Legacy `src/agent3d/geo_nodes.py` remains untouched.

## [2.4.0] - 2026-12-29

### Added
- **Object Constraints & Safe AST Drivers (`src/agent3d/constraints.py`)**: All 17 ObjectConstraints (`copy_location`, `copy_rotation`, `copy_scale`, `copy_transforms`, `track_to`, `damped_track`, `locked_track`, `child_of`, `follow_path`, `clamp_to`, `limit_location`, `limit_rotation`, `limit_scale`, `maintain_distance`, `floor`, `shrinkwrap`, `transformation`) with `influence` blending and stack reordering (`move_constraint`), plus AST-sandboxed math `PropertyDriver` evaluator supporting cross-object properties, time/frame, distance, physics state, and object/light/material/modifier targets.
- **Extended BMesh Modifier Stack (`src/agent3d/modifier_stack.py`)**: 32 new non-destructive modifiers (`screw`, `skin`, `wireframe`, `weld`, `build`, `mask`, `edge_split`, `armature`, `curve`, `cast`, `hook`, `mesh_deform`, `laplacian_deform`, `laplacian_smooth`, `corrective_smooth`, `simple_deform` twist/bend/taper/stretch, `warp`, `wave`, `normal_edit`, `data_transfer`, `uv_project`, `uv_warp`, `mesh_to_volume`, `volume_to_mesh`, `volume_displace`, `multires`, `adaptive_subdivision`, `geometry_nodes`, `vertex_weight_edit`/`mix`/`proximity`, `simulation`) plus quad-preserving Catmull-Clark with attribute & vertex-group preservation, angle/weight/group bevel, quad remesh, vertex-group masking, independent `bake_modifier()`, per-stage `inspect_modifier_stage()`, and separate `preview`/`final` quality profiles.
- **SDK, Depsgraph & Registry Integration**: Added `Scene.drivers`, `Scene.add_driver()`, `Scene.physics_state`, `Scene.set_physics_state()`, `SceneObject.add_constraint()`, `move_constraint()`, `track_to()`, `inspect_modifier_stage()`, `bake_modifier()`, and registered `scene.constraints` / `scene.drivers` in `api_registry.py`.

## [2.3.0] - 2026-12-29

### Added
- **Universal Scene Data Model (`src/agent3d/scene_data.py`)**: Full ID Data Block architecture (`scene.objects`, `meshes`, `materials`, `textures`, `images`, `cameras`, `lights`, `collections`, `curves`, `armatures`, `actions`, `node_groups`, `world`, `simulations`, `render_settings`), shared Data Blocks, linked & independent duplicates, nested collections, parent-child transforms, Local/World/Parent/Custom spaces, Origin & Pivot, `apply_transform()`, custom properties, external library linking (`scene.libraries`), and multi-scene projects (`create_scene`, `activate_scene`, `list_scenes`).
- **Incremental Dependency Graph (`src/agent3d/depsgraph.py`)**: Arbitrary property links, subsystem dependencies, component dirty flags, incremental recalculation, per-modifier caching, lazy geometry evaluation (`obj.evaluated()`), parallel branch evaluation (`evaluate(parallel=True)`), arbitrary time evaluation, recalculation explanations (`explain_recalc`), and cycle diagnostics.
- **Editable vs Evaluated Separation**: Persistent editable `SceneDataModel` under `.agent3d/scenes/` paired with `scene.publish_data_model()` to publish GLB revisions without losing quad/n-gon topology, curves, dependencies, or custom attributes.

## [2.2.0] - 2026-12-29

### Added
- **Native BMesh Polygon Kernel (`src/agent3d/bmesh.py`)**: Editable vertices, edges, faces, and face corners (`BMLoop`) with half-edge/radial connectivity, true quad and n-gon preservation (ear-clipping triangulation only at export time), stable element UIDs with lineage tracking, `vertex_groups`, arbitrary domain `attributes` (`point`, `edge`, `face`, `corner`), edge `crease`/`sharp`/`seam`, and full modeling operations (`edge_loop`, `edge_ring`, `loop_cut`, `bisect`, `knife`, `inset_faces`, `extrude_along_normals`, `extrude_individual_faces`, `bridge_edge_loops`, `bevel_edges`, `merge_by_distance`, `dissolve_verts`/`edges`/`faces`, `split_faces`, `separate_faces`, `fill`, `grid_fill`, `poke_faces`, `spin`, `screw`, `edge_slide`, `vertex_slide`, `proportional_move`, `recalc_normals`).
- **Semantic Selection Engine (`src/agent3d/selection.py`)**: Geometric, spatial (`facing`, `exclude_facing`, `near`, `height`, `inside_bounds`), semantic (`role`, `tags`, `group`, `name_pattern`), pixel raycast (`select_by_pixel`), 2D mask (`select_by_mask`), geometric similarity (`select_similar`), symmetry (`select_symmetric`), repeating pattern clustering (`find_repeating_patterns`), camera visibility/occlusion (`select_visibility`), named saved selections, and topology-change recovery with explicit ambiguity reporting (`resolve_mesh_selection`).
- **SDK & MCP Integration**: `scene.edit_mesh(obj_id)` context manager with persistent editable BMesh storage under `.agent3d/bmeshes/` (preserving quads/n-gons across consecutive edits), `scene.select(...)`, `scene.save_selection(...)`, `scene.get_selection(...)`, registered in `api_registry.py`.

## [2.1.0] - 2026-12-29

### Added
- **Structured Error Model (`src/agent3d/errors.py`)**: `Agent3DError` (subclasses `ValueError` for backwards compatibility), `ValidationError`, `StaleRevisionError`, `MergeConflictError`, `TransactionError`, `classify_error()`, and machine-readable `ERROR_CATALOG` with recovery hints.
- **Typed API Registry & Discovery (`src/agent3d/api_registry.py`)**: Single source of truth for SDK & MCP operations with JSON Schema (Draft 2020-12), units, ranges, defaults, examples, compatibility metadata, backend capability probing (`scene.capabilities()`), intent search (`scene.search()`), dry-run call validation (`scene.validate_call()`), and dynamic MCP schema generation (`generate_mcp_schemas()`, `generate_run_code_description()`).
- **MCP Tools `discover` and `job` (`src/agent3d/server.py`)**:
  - `discover`: `list`, `describe`, `schema`, `mcp_schemas`, `capabilities`, `search`, `validate_call`, `errors`, `version`, `read_stdout`.
  - `job`: `submit`, `status`, `progress`, `cancel`, `pause`, `resume`, `result`, `logs`, `list`.
- **Universal Transactions, Persistent Drafts & Revision Branching (`src/agent3d/transactions.py`)**:
  - `scene.transaction()` supporting all SDK write operations, nested transactions, named savepoints, `dry_run=True`, in-draft `undo()`/`redo()`, selective `revert_operation(op_id)`, `save_draft()`/`load_draft()` surviving MCP restarts, and validated atomic `commit(validate=True)`.
  - Revision branching (`scene.branch`, `scene.branches`, `scene.checkout`), variant diffing (`scene.diff_revisions`, `scene.compare_branches`), and 3-way object-level merging (`scene.merge`) with conflict detection and resolution strategies (`fail`, `ours`, `theirs`, per-item `resolutions`).
- **Async Job Manager (`src/agent3d/jobs.py`)**: Priority queue background worker with `scene.jobs` and `scene.render_async()`, pause/resume/cancel, progress tracking, and persistent job state/logs.
- **Code Mode Upgrades**: Increased script limit to 200,000 chars (`save_script`/`run_script` for arbitrary sizes) and paginated overflow stdout retrieval (`stdout_id`, `stdout_total_chars`, `stdout_truncated`, `scene.read_stdout()`).

### Changed
- Added `restore` action to MCP `assembly` tool and CLI (`agent3d.assembly`).
- Promoted `mesh_op` as the primary action name across SDK, MCP, and CLI while preserving `blender_op` as a backwards-compatible alias.
- Extended `Session` and MCP `agent_session` with `undo`, `redo`, `save_draft`, `load_draft`, `patch`, `add_asset`, `mesh_op`, `geo_nodes`, `region`, `animate`, and `set_lighting` for full parity with `assembly`.
- Synchronized `run_code` MCP tool description directly from the typed SDK registry.
