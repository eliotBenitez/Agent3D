# Scene Specification (`mode: "solid"`), Imports, Assets & Hybrid Ops

Reference matching `src/agent3d/solid.py`, `src/agent3d/assets.py`, `src/agent3d/hybrid.py`, `src/agent3d/mesh_gateway.py`, and `src/agent3d/graph.py`.

## 1. Top-Level `mode: "solid"` Document

Allowed root keys: `mode`, `params`, `objects`, `imports`, `blender_ops`, `animation`, `rigs`, `scene`.

| Constraint | Limit |
|---|---|
| `len(objects) + len(imports)` | `1..1024` |
| `ops` per solid | `0..64` |
| Total copies from `mirror` + `array` | `<= 128` |
| `imports` | `<= 32` |
| `blender_ops` | `<= 128` |
| Numeric scalars and `$param` references | `-1000..1000` |
| Pattern counts (`count`, `ring`, `line`) | `1..64` (int) |
| Object/group/parameter identifier | `^[a-z][a-z0-9_]{0,35}$`, not `floor` |

Any numeric field can reference a declared key in `params` using `"$name"` (values in `params` must be `int` or `float`).

## 2. Object Fields in `objects`

Allowed keys: `shape` (required), `ops`, `at` (`[x, y, z]`, m), `rotate` (`[rx, ry, rz]`, deg Euler XYZ in parent frame), `parent`, `color` (`#RRGGBB`), `metallic` (`0..1`), `material` (PBR dict, see [materials-lighting-render.md](materials-lighting-render.md)), `group`, `genus` (non-negative int), `avoid` (list of object IDs forbidden to intersect), `animate`, `rig`.

### Hierarchy and Contacts
- `parent` creates a rigid local frame; `at` and `rotate` are evaluated relative to the parent. Missing parents and cycles are rejected.
- `avoid` is checked against `surface_hits` (triangle intersections, including coplanar contacts) in `glb_tools.py`.
- `genus` asserts total topological genus of a closed mesh (e.g., a torus or flange with 1 through-hole has `genus: 1`).

## 3. Solid `shape` Primitives

| Shape | Syntax | Notes |
|---|---|---|
| `box` | `["box", x, y, z]` | Full extents > 0 |
| `cylinder` | `["cylinder", r, h]` | Radius and height > 0 |
| `sphere` | `["sphere", r]` | Radius > 0 |
| `cone` | `["cone", r0, r1, h]` | `r0 > 0`, `r1 >= 0`, `h > 0` |
| `torus` | `["torus", R, r]` | Major and minor radii > 0 |
| `extrude` | `["extrude", poly2d, h]` or `["extrude", poly2d, [z0, z1], holes?]` | `poly2d`: 3..128 `[x, y]` points; up to 32 holes |
| `revolve` | `["revolve", [[r, z], ...]]` | 3..128 points, `r >= 0`, at least one `r > 0` |
| `loft` | `["loft", [[z, poly2d], ...]]` | 2..32 sections, 3..64 points each |
| `tube` | `["tube", path3d, r \| [r1, ...]]` | 2..64 `[x, y, z]` points, radius > 0 |
| `arc_tube` | `["arc_tube", [cx, cy, cz], rx, rz, start, end, r]` | Swept arc tube |
| `join` | `["join", [sub1, sub2, ...]]` | 2..16 sub-shapes (`shape` arrays or `{shape, ops}` dicts) |
| `sweep` | `["sweep", prof2d, path3d, opts?]` | `opts`: `spline` (1..64), `scale_end`, `twist`, `closed` (bool) |
| `sheet` | `["sheet", rows3d, t, wrap_u?]` | Equal-length 2..32 × 2..32 grid, thickness `t > 0` |
| `gear` | `["gear", teeth, module, h, bore?]` | `teeth`: 6..120 (int) |
| `thread` | `["thread", r_minor, r_major, pitch, turns]` | `0 < r_minor < r_major`, `turns`: 1..32 |
| `text3d` | `["text3d", text, size, depth]` | 1..32 ASCII chars `[A-Za-z0-9 ._:\-+/()!?&]` |

## 4. Solid `ops`

Applied sequentially in list order. Each entry requires an `op` field:

| `op` | Fields | Details |
|---|---|---|
| `cut`, `add`, `intersect` | `shape`, `at?`, `rotate?`, `ring?`, `line?` | `ring: [n, r]` circular pattern in XY; `line: [n, dx, dy, dz]` linear pattern (choose one, not both) |
| `bevel` | `edges`, `width`, `segments?` | `edges` ∈ `vertical`, `horizontal`, `top_rim`, `bottom_rim`, `outer_rim`, `rim`, `convex`, `all`; `segments`: `1..64` (1 = chamfer, 3+ = fillet) |
| `move`, `rot` | `xyz: [x, y, z]` | Local translation / rotation |
| `scale` | `xyz: [sx, sy, sz]` | All > 0 |
| `shell` | `thickness`, `open_top?` | Hollow shell (`open_top` defaults to `true`) |
| `inset` | `side`, `amount`, `depth?` | `side` ∈ `top`, `bottom`, `left`, `right`, `front`, `back`, `sides`, `all` |
| `bisect` | `normal`, `offset?` | Plane cut |
| `remesh` | `voxel_size?` | `0..1` |
| `smooth` | `angle?` | `0..180` |
| `subsurf` | `levels?` | `1..3` (int) |
| `deform` | `kind`, `axis?`, `angle?`, `factor?`, `path?` | `kind` ∈ `bend`, `twist`, `taper`, `curve`; `axis` ∈ `x`, `y`, `z` |
| `mirror` | `axis` | `x`, `y`, or `z`; keeps original (`copies *= 2`) |
| `array` | `count`, `step: [dx, dy, dz]` | `copies *= count` |

### Quick Local Edit: `action: "region"`
Appends an operation relative to a chosen object side without rewriting the whole `ops` list:
- Fields: `id`, `kind` (`cut_hole`, `cut_box`, `add_boss`, `add_box`, `inset`, `bevel`, `bisect`, `shell`), `side` (`top`, `bottom`, `front`, `back`, `left`, `right`), optional `at`, `radius`, `width`, `height`, `depth`.

## 5. Curated Asset Library (`add_asset`)

Invoke `assembly("add_asset", data={"asset": "<id>", ...}, expected=rev)`. Optional fields: `id`, `at`, `rotate`, `scale`, `material`, `color`, `metallic`, `group`.

| Asset ID | Category | Description | Default Material |
|---|---|---|---|
| `pedestal_round` | `studio` | Beveled cylindrical display pedestal | `marble` |
| `display_plinth` | `studio` | Rectangular plinth with rounded edges | `concrete` |
| `studio_backdrop` | `studio` | L-shaped product cyclorama backdrop | `matte_plastic` (`#dce2e8`) |
| `lamp_spot` | `studio` | Conical spotlight housing with lens cavity | `anodized_black` |
| `crate_beveled` | `props` | Cube with all edges beveled | `walnut` |
| `gear_blank` | `props` | Hollow flange ring with 6 bolt holes | `titanium` |
| `hex_tile` | `architecture` | Beveled hexagonal tile/podium | `terracotta` |
| `arch_frame` | `architecture` | Rectangular frame with circular cutout | `brass` |

## 6. Mesh Imports (`import_mesh`) & Generation (`generate_mesh`)

- **Formats**: `glb`, `obj`, `stl`, size `1 byte .. 16 MB`. Assets are content-addressed by SHA-256 under `<project>/assets/<hash16>.<ext>`.
- **Preferred call**: `{"path": "/abs/file.glb", "id": "hero", "at": [0, 0, 0], "rotate": [0, 0, 0], "scale": 1.0}`. Base64 `content` + `filename` also works but consumes many tokens.
- **GLB PBR preservation**: embedded textures (base color, normal, metallic/roughness, occlusion, emissive, `alphaMode: "MASK"`) are preserved and forwarded to the renderer.
- **Mesh gateway (`generate_mesh`)**: `prompt`, `provider` (`"auto"` / `"procedural"` / `"http"`), `format` (`"obj"` / `"glb"` / `"stl"`), plus `id`, `at`, `rotate`, `scale`, `material`. External HTTP generation uses `MESH_GEN_URL` (and optional `MESH_GEN_API_KEY`); otherwise `auto` falls back to the offline procedural generator.

## 7. Hybrid Operations (`blender_ops` / `action: "blender_op"`)

Executed by the pure Python/NumPy `mesh_stage` (zero Blender, zero Bob) over native geometry and imports:

| `op` | Key Fields & Constraints |
|---|---|
| `uv_unwrap` | `id`, `method` (`smart`, `cube`, `cylinder`, `sphere`), `angle_deg` (`1..89`), `margin` (`0..0.5`) |
| `edit` | `id`, `kind` (`subdivide`, `smooth`, `bevel`, `decimate`, `remesh`, `solidify`, `extrude_region`), `cuts` (`1..4`), `smoothness` (`0..1`), `iterations` (`1..30`), `factor` (`0..1`), `offset` (`-1..1`), `segments` (`1..8`), `ratio` (`0.05..0.95`), `voxel_size` (`0.002..0.5`), `thickness` (`0.0005..0.5`), `at`, `radius`, `side`, `depth` |
| `sculpt` | `id`, `brush` (`inflate`, `grab`, `smooth`, `flatten`, `pinch`, `draw`, `clay`, `crease`, `scrape`, `snake_hook`), `at` or `strokes` (`1..128`), `radius` (`0.005..50`), `strength` (`-2..2`), `delta`, `falloff` (`smooth`, `sharp`, `sphere`), `symmetry` (`["x","y","z"]`), `mask` (`at`+`radius` or `axis`+`min`/`max`, `invert`), `detail_size` (`0.005..2.0`, conforming local subdivision), `spacing` (`0.05..2.0`). See [examples/sculpted_bust.json](../examples/sculpted_bust.json). |
| `shape_key` | `id`, `name` (`[A-Za-z][A-Za-z0-9_]{0,31}`), `kind` (`inflate`, `grab`, `pinch`, `stretch`, `twist`), `at`, `radius`, `strength`, `delta`, `axis`, `value` (`0..1`), `animate` (2..64 `[frame, value]` pairs) |
| `rigid_body` | `active` (1..32 IDs or `{id, mass, restitution, friction, shape}`), `passive`, `frames` (`10..240`), `fps` (`1..60`), `gravity` (`-50..50`); `shape` ∈ `CONVEX_HULL`, `MESH`, `BOX`, `SPHERE` |
| `cloth` | `id`, `colliders`, `frames` (`10..120`), `fps` (`1..60`), `subdivide` (`0..24`), `pin` (`none`, `corners`, `top`), `mode` (`animate`, `drape`), `samples` (`4..16`), `thickness`, `mass`, `stiffness` |
| `skin_rig` | `id`, `preset` (`biped`, `quadruped`, `arm`, `tentacle`) or `bones`, `mode` (`capsule`, `rigid`), `falloff` (`1..12`), `frames` (`1..240`), `fps` (`1..60`), `clip`, `keyframes`, `ik` (2-bone pole IK & FABRIK), `constraints` (`look_at`, `copy_rotation`, `limit_rotation`) |
| `terrain_slab` | `name`, `preset` (`valley`, `ridge`, `diorama`), `bounds: [x0,x1,y0,y1]`, `res: [nx,ny]` (`8..160`), `seed`, `height_scale` (`0.05..10`), `river`, `strata`, `towpath`, `stones` (`0..600`), `reeds` (`0..1200`), `contours` (`0..24`), `palette`, `floor_z` |
| `foliage` | `name`, `preset` (`twilight_forest`, `diorama_trees`, `canopy_hero`), `trees` (1..80 4-tuples), `terrain_preset`, `terrain_seed`, `terrain_params`, `clear_boxes`, `seed`, `detail` (`low`, `high`) |
| `point_cloud` | `name`, `sources` (1..12: `class`, `targets`, `color`, `emission`, `radius`, `density_pitch`, `max_points`, `drop_prob`, `ring_min`, `ring_max`, `center`), `noise`, `reveal`, `frames`, `fps`, `seed`, `bounds` |

> **Ordering rule**: any topological `edit` (except `smooth`) must run **before** creating a `shape_key` on the same object.

## 8. Geometry Nodes (`geo_nodes` / `action: "geo_nodes"`)

Deterministic pure-Python JSON DAG graphs (`doc["geo_nodes"]`, up to 32 graphs and 64 nodes each) that compile with **zero Bob or Blender dependency** and support `$param` references in all node and field inputs. Call `catalog` for `geo_node_types` and `geo_field_types`.

- **Primitives (`geometry`)**: `box`, `grid`, `uv_sphere`, `icosphere`, `cylinder`, `cone`, `torus`, `object_info`.
- **Curves (`curve` → `geometry`)**: `curve_line`, `curve_circle`, `curve_bezier`, `curve_to_mesh` (parallel-transport sweep with optional `profile` curve and `caps`).
- **Modifiers (`geometry` → `geometry`)**: `transform`, `subdivide` (`level` `1..3`), `set_position` (constant vector or scalar field, `along_normal`, `selection` field filter), `solidify` (`mode`: `"z"` / `"normal"`), `join_geometry`, `array`.
- **Points & instancing**: `distribute_points` (area-weighted sampling with optional Poisson `min_distance` and `selection` field, max `2000`), `mesh_to_points` (`vertices` / `faces`), `instance_on_points` (`align_normal`, field `scale`/`rotate_z`).
- **Fields**: `noise` (3D fBm), `voronoi` (3D Worley F1), `wave` (directional or radial), `gradient` (`x`/`y`/`z`/`radial`), `random`, `math` (`add`, `sub`, `mul`, `div`, `min`, `max`, `pow`, `abs`, `clamp`, `smoothstep`).
- **Safety**: socket types (`geometry`/`curve`/`points`) and acyclic DAG topology are validated before evaluation; triangle budget caps at `500,000`. See [examples/geo_nodes_garden.json](../examples/geo_nodes_garden.json).

## 9. Legacy Support-Graph Mode (without `mode: "solid"`)

Older axis-aligned support-graph format (see [ASSEMBLIES.md](../ASSEMBLIES.md)): `shape` (`box`/`cylinder`), `size: [x, y, z]`, `on: [ids]` (`[]` = floor), `xy: [x, y]`, `group`, `color`. `query` filters combine with AND: `id`, `group`, `shape`, `on`, `near`, `radius`. Rotations, PBR textures, and `render_photo` require `mode: "solid"`.
