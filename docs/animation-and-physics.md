# Animation, Rigging, Video & Physics

Reference matching `src/agent3d/animate.py`, `src/agent3d/hybrid.py`, and `src/agent3d/factory_live.py`.

## 1. Global `animation` Block

Allowed fields:
- `fps`: int `1..60` (default `24`).
- `frames`: int `2..480` (default `48`).
- `shutter`: `0..1` (motion blur).
- `clips`: `1..12` clip entries — string name or `{name, duration (0.1..30), loop (bool)}`.
- `camera`: `{at, look, fov?}` (static value or keyframe track; `fov`: `10..120`).

## 2. Per-Object Animation (`objects.<id>.animate`)

Allowed keys: `move`, `rotate`, `scale`, `follow`.

Native GLB export sets the default object pose to the first animation sample, so still renders and frame zero use the same transforms. Static placement comes before animated scale, rotation and translation. To rotate several parts around one pivot, place each part at its local offset with `at` and give the parts the same `animate.rotate` and `animate.move` tracks. Rebuild previously exported GLBs to update their default pose.

### Keyframe Tracks
```json
{
  "keys": [[0.0, [0, 0, 0]], [1.0, [0, 0, 0.4], "bounce"], [2.0, [0, 0, 0]]],
  "ease": "smooth",
  "loop": true
}
```
- `ease`: `smooth`, `linear`, `hold`, `in`, `out`, `bounce`, `spring`.
- `loop`: `false`, `true`, `"pingpong"`.
- Keyframe count: `2..64` (up to `481` when `ease == "linear"` for sampled trajectories).
- `rotate` also accepts constant spin: `{"spin": [rx, ry, rz]}`.

### Path Following (`follow`)
`{"path": [[x,y,z], ...], "duration": 2.0, "bank": 0.0, "offset": 0.0}` (`path`: `2..64` points, `duration`: `0.1..120`).

## 3. Procedural Rigs (`rigs` and `objects.<id>.rig`)

Up to 8 rigs may be defined in `rigs`. Each rig specifies **either** `preset` **or** custom `bones` (not both):

- `preset`: `biped`, `bird`, `quadruped`.
  - Optional: `size` (`0.1..20`), `joints` (override joint positions), `root` (bool), `names` (`humanoid`, `mixamo`, `unreal`), `add` (up to 16 extra bones `{name, head, tail, parent, role?: "socket"}`).
- `bones`: `1..64` entries `{name, head, tail, parent}` (`head`/`parent` may be `0` for root).
- Object binding: `"rig": "hero_rig"` or `"rig": {"id": "hero_rig", "bones": "head" | ["arm_l", "arm_r"]}`.

### Pose (`pose`)
- `cycle`: `walk`, `run`, `idle`, `jump`, `turn`, `wave`, `attack`, `flap`, `glide` (or `"$clip"` to match the active clip name).
- `style` (`0.1..3.0`), `stride` (`0.05..5.0`), `travel` (bool), `path` (`2..64` points), `move`, `bones` (scalars, 3-vectors, or keyframe tracks).
- `reach` (IK, up to 16 targets): `{"bone": "...", "at": [x,y,z] | track, "bend"?: [x,y,z], "turn"?: ...}`.
- `jiggle` (secondary spring physics): `{"bones": [...], "stiffness": 0.1..50, "damping": 0..5, "gravity": ..., "wind": [x,y,z], "loop": ..., "bend": 1..180, "slide": bool}`.
- `clips`: up to 12 named nested poses keyed by clip name.

Update animations or rigs via `assembly("animate", data={...}, expected=rev)` or `scene.animate(data)`.

### glTF 2.0 Skinning (`skin_rig` / `scene.skin_rig(...)`)

Pure-Python skeletal skinning (`src/agent3d/rigging.py`) writes real glTF 2.0 `skins` (`JOINTS_0`, `WEIGHTS_0`, `inverseBindMatrices`, joint node hierarchies, and skeletal animation channels) for native solids, imported meshes, and `geo_nodes` outputs:

- **Presets**: `biped`, `quadruped`, `arm`, `tentacle` (or custom `bones`: `[{name, head, tail, parent}]`).
- **Auto-weights**: `mode: "capsule"` (inverse distance falloff, top 4 influences normalized to `1.0`) or `"rigid"`.
- **IK**: 2-bone chains use analytical law-of-cosines IK with optional `pole` vector; 3..8-bone chains use FABRIK.
- **Constraints**: `look_at`, `copy_rotation` (`influence`), `limit_rotation` (`min_deg`/`max_deg`).
- See [examples/rigged_arm.json](../examples/rigged_arm.json).

## 4. Video Export (`render_video`)

```python
scene.render_video(fmt="mp4", frames=24, size="480x360", clip="walk")
```
- Formats: `"gif"` and `"mp4"` (MP4 requires `ffmpeg` on `PATH`).
- Written to `<project>/anim-NNN.<fmt>`.
- For hybrid scenes (`imports`/`blender_ops`), frame count is capped at 24 per `render_video` call.
- The native `agent3d` engine renders both static stills (`render_photo`) and video/GIF animations (`render_video` via `animate_native.render_glb_video`).

## 5. Hybrid Physics (`blender_ops`)

- **`rigid_body`**: bakes rigid-body trajectories (`active`: 1..32, `passive`: list of IDs, `frames`: `10..240`, `fps`: `1..60`, `gravity`: `-50..50`, collision shapes: `CONVEX_HULL`, `MESH`, `BOX`, `SPHERE`).
- **`cloth`**: bakes cloth motion (`id`, `colliders`, `frames`: `10..120`, `pin`: `none`/`corners`/`top`, `mode`: `animate`/`drape`, `subdivide`: `0..24`, `samples`: `4..16`, `thickness`, `mass`, `stiffness`).

## 6. Live Robot Factory Physics (MuJoCo, Optional)

Install optional dependencies:

```bash
uv pip install -e '.[contacts]'
```

- Uses `demos/factory` (requires a revision containing `line_pallet` and clip `contacts`).
- Managed through Studio HTTP API `POST /api/<project>/edit` with `"action": "factory_live"` (private sessions, max 8 concurrent, zero writes to the project):
  - `{"op": "start"}` → returns `token`, `poses`, `drives`, `hz`, `total`, `mechanisms`, `parts`.
  - `{"op": "advance", "token": "...", "steps": 1..96, "grip": ..., "traction": ..., "gravity": ..., "drag": 0, "impulse": 0}` → returns updated `poses`, `forces`, `drives`, `stall`, `events`, `fell`, `penetration`, and `passed` when finished/stalled.
  - `{"op": "reset", "token": "...", "obstacle": ...}` — resets the simulation with an optional obstacle.
  - `{"op": "stop", "token": "..."}` — releases the session.
