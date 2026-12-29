# PBR Materials, Lighting & Native CPU Path Tracer (`agent3d`)

Reference matching `src/agent3d/materials.py`, `src/agent3d/native_photo.py`, and `src/agent3d/native_photo.cpp`.

## 1. Per-Object `material` Fields

Set inline on an object/import (`"material": {...}`) or via `assembly("material", data={...}, expected=rev)`. Passing `null` clears a field.

| Field | Type / Range | Description |
|---|---|---|
| `preset` | preset name below | Base PBR preset; explicit fields override it |
| `color`, `color2`, `emissive` | `#RRGGBB` | Base albedo, secondary shader color, emissive color |
| `metallic`, `roughness`, `transmission`, `clearcoat`, `sheen`, `subsurface`, `wear`, `dirt`, `grime`, `aniso`, `alpha` | `0..1` | Core PBR and procedural weathering parameters |
| `ior` | `1..3` | Index of refraction (default `1.5`, water `1.333`) |
| `emission` | `0..100` | Emissive strength multiplier |
| `shader` | shader name below | Procedural shader preset |
| `scale` | `>0 .. 500` | Procedural shader scale |
| `bump` | `0..20` | Procedural bump strength |
| `round` | `0..0.1` | Shader edge-rounding radius |
| `fur` | object | `length` (`0.002..0.5`), `density` (`0.05..10`), `thick` (`0.0005..0.05`), `lift`/`clump`/`curl` (`0..1`), `color`, `tip` |

### Material Presets (`MATERIAL_PRESETS`, 28)
`anodized_black`, `brass`, `brick`, `brushed_steel`, `carbon_fiber`, `ceramic`, `chrome`, `clay`, `copper`, `emissive_cyan`, `fabric`, `frosted_glass`, `glass`, `gold`, `leather`, `marble`, `matte_plastic`, `neon`, `obsidian`, `plastic`, `rubber`, `steel`, `terracotta`, `titanium`, `velvet`, `walnut`, `water`, `wood`.

### Procedural Shaders (`SHADERS`, 12)
`alpine`, `brick`, `checker`, `gradient`, `marble`, `noise`, `ripple`, `voronoi`, `wave`, `windows`, `wood`, `stripes`.

### Lighting Presets (`SCENE_PRESETS`, 8)
`cyberpunk`, `daylight`, `dramatic`, `gallery`, `night`, `product_white`, `studio`, `sunset`. Apply via `material` with `{"scene_preset": "studio"}` or `scene.set_lighting("studio")` (preserves existing `camera` and `ground`).

## 2. `scene` Configuration

Allowed keys: `camera`, `camera_track`, `world`, `lights`, `ground`, `render`.

### `camera` and `camera_track`
- `at`, `look` — 3D coordinates (must differ).
- `fov` (`10..120`, deg), `aperture` (`0..0.2`, m — depth of field), `focus` (`0.05..100`, m), `exposure_bias` (`-6..6`, EV), `ortho` (bool), `ortho_scale` (`0.1..100`), `shift_x`/`shift_y` (`-0.5..0.5`).
- `camera_track`: 2..64 keyframes `{t, at, look, fov?, ortho_scale?, shift_x?, shift_y?, aperture?, focus?}` (`t >= 0`, non-decreasing).

### `world`
- `environment`: `"misty_pines"` — if `web/<name>.hdr` exists, the native engine loads HDR `float32` linear RGB directly; otherwise it decodes `.jpg` using exact sRGB EOTF.
- `strength` (`0..10`) — environment intensity multiplier.
- Procedural sky: `top`, `horizon`, `bottom`, `color` (`#RRGGBB`), `physical` (`1..10`), `sun` (`[x,y,z]`), `sun_strength` (`0..20`), `fog` (`0..1`), `fog_height` (`0.1..200`).
- `mist` (bounded homogeneous volume): `center` (`[x,y,z]`), `size` (`[sx,sy,sz] > 0`), `color` (`#RRGGBB`), `density` (`0..0.2`, m⁻¹), `anisotropy` (`-0.9..0.9`, Henyey–Greenstein phase; `0` = isotropic scattering).

### `lights` (up to 16)
- `kind`: `area`, `point`, `spot`, `sun` (**note**: the native `agent3d` engine supports `area` and `point`).
- `at`, `look`, `dir` (`[x,y,z]`), `color` (`#RRGGBB`), `power` (`0.1..50000`, W), `size` (`0.05..50`, m), `angle` (`5..175`), `blend` (`0..1`).
- `visible_glossy` (bool, default `true`) — when `false`, suppresses specular highlights in `response()` while keeping diffuse illumination.
- `visible_transmission` (bool, default `true`) — when `false`, excludes the light from transmission paths / caustic photon map.

### `ground`
`false` (disabled) or `{color, roughness, shader}`.

### `render`
| Field | Range / Values | Description |
|---|---|---|
| `engine` | `"agent3d"`, `"cycles"`, `"eevee"` | `"agent3d"` selects the built-in CPU path tracer |
| `photo` | bool | Legacy compatibility flag (native `agent3d` path tracer is always used) |
| `spp` | `4..256` (int) | Samples per pixel |
| `tonemap` | `"aces"`, `"agx"`, `"filmic"`, `"none"` | Defaults to **`"aces"`** in `agent3d` for backward compatibility; set **`"agx"`** for Cycles parity |
| `look` | string (max 48 chars) | AgX look transform (see below) |
| `exposure` | `-6..6` | Exposure in EV (`2^exposure`) |
| `bloom` | `0..1` | Linear bloom post-effect |
| `lens`, `round`, `transparent` | — | Post-effects / transparent RGBA background (`transparent` supported natively) |
| `volume_bounces` | `0..8` (int) | Max secondary volume bounces (`0` = single scattering, matching Cycles) |
| `water_material` | material name (e.g. `"m_lake"`) | Adds procedural wind ripples to water normals |
| `caustic_photons` | `10000..4000000` (int) | Caustic photon map count (auto by default) |
| `caustic_radius` | `0.001..2` (m) | Photon gather radius (6× for mist volume) |

Supported `render.look` values (case-insensitive). The numbers below describe the built-in approximation.
- `AgX - Very Low Contrast` (`contrast=0.7, sat=1.0`)
- `AgX - Low Contrast` (`contrast=0.8, sat=1.0`)
- `AgX - Medium Low Contrast` (`contrast=0.9, sat=1.05`)
- `AgX - Base Contrast` / `""` / `"none"` (`contrast=1.0, sat=1.0`)
- `AgX - Medium High Contrast` (`contrast=1.2, sat=1.0`)
- `AgX - High Contrast` (`contrast=1.4, sat=0.95`)
- `AgX - Very High Contrast` (`contrast=1.6, sat=0.90`)

## 3. Native CPU Path Tracer (`render.engine = "agent3d"`) & GPU Backend (`"agent3d_gpu"`)

### Vulkan path tracing (`render.engine = "agent3d_gpu"`)

The [Vulkan integrator](modeling.md) traces paths, shades surfaces and volumes, and evaluates lighting and diagnostic passes on the GPU. Install the CPU dependencies below plus Vulkan headers and loader, and glslc or glslangValidator. The worker compiles `rays.comp` to SPIR-V and caches the executable alongside it. The standalone `gpu_fast` preview retains the older C++17 and GLSL renderer.

Use `scene.render_photo(backend="gpu", transparent=True)` or `backend="cpu"` for RGBA PNG output, including scenes with imported meshes and modifiers. Both backends default to RGB. For timing comparisons, warm the compiler cache and use the same GLB, camera, sample count and resolution. Pipeline setup, data transfers and denoiser startup can dominate small frames. See [ray queries and GPU post-processing](modeling.md#ray-queries-and-gpu-post-processing) for backend controls and OCIO precision.

### Build & Caching (CPU `agent3d`)
`src/agent3d/native_photo.cpp` compiles automatically on first use into `$XDG_CACHE_HOME/agent3d/photo-<sha20>` (or `~/.cache/agent3d`). Requires `g++` with OpenMP, `glm`, `embree4`, and `OpenImageDenoise 2` headers/libraries. Editing `.cpp` automatically invalidates the cache hash.

### Physical Pipeline (Cycles Parity)
- **Color management.** The CPU renderer decodes sRGB texels before bilinear interpolation. Normal maps and material channels stay linear. For a named AgX contrast look, set `AGENT3D_OCIO` to a local `config.ocio` with a linear Rec.709 scene role, the requested look and an AgX view on the sRGB display. This path requires the OpenColorIO 2 development library. On Linux, Agent3D also detects system headers and AgX configurations in `/usr/share/blender/*/datafiles/colormanagement`. It applies exposure, the look and the display transform once in that order. The renderer uses built-in analytical AgX when no configuration is selected or when you set `AGENT3D_OCIO=off`. Neither path invokes Blender.
- **Materials and lighting.** Normal strength blends the base and mapped normals. Direct lighting samples the solid angle of spherical point lights and allows partially visible lamps at grazing incidence. Multi-light scenes use two direct lighting estimates on the first surface, including surfaces seen through windows. A Blackman–Harris filter distributes camera rays and denoising guides over the same pixel footprint.
- **HDR environment**: direct `float32` linear RGB transport from `.hdr`, 2D CDF importance sampling (`EnvSampler`) with MIS.
- **Principled BSDF**: does **not** multiply baked `occlusionTexture` into `Base Color` (matching Blender's glTF importer); precomputed `32×32` GGX VNDF split-sum LUT (`BrdfLut`) for dielectric energy conservation and metallic multiscattering; exact Smith-GGX `G2/G1` without hard clamps.
- **Lighting, glass & mist**: square `area` lights, NEE for opaque emissive meshes (`cutoff < 0`) with MIS, Snell/Fresnel dielectric glass with nested media and Beer–Lambert absorption (`KHR_materials_volume`), photon-mapped caustics, single/multi-bounce `mist` scattering (`tnear = 0` for volume shadow rays), diffuse depth 4, indirect sample clamp `10.0`, `wMis = 1` through glass and on terminal bounces, Open Image Denoise (HDR + `albedo` + `normal`).

## 4. Verified Cycles-Parity Recipe (`demos/lodge` rev 4)

The archived v4 lakeside cabin renders achieved RGB MAE **`5.43 / 4.98 / 5.19`** (0–255) against Cycles references across `lake / deck / dock` (2.3–2.8× closer than v3):

```json
{
  "world": {
    "environment": "misty_pines",
    "strength": 1.28,
    "mist": {
      "center": [0, 22, 10],
      "size": [84, 36, 32],
      "color": "#daecff",
      "density": 0.051,
      "anisotropy": 0.0
    }
  },
  "lights": [
    {
      "kind": "area", "at": [3, -6, 13], "look": [0, 0, 2],
      "power": 1500, "size": 11, "color": "#deedff",
      "visible_glossy": false
    },
    {
      "kind": "point", "at": [-0.46, 1.08, 4.54],
      "power": 133.2, "size": 0.5, "color": "#ffad6e",
      "visible_glossy": false, "visible_transmission": false
    }
  ],
  "render": {
    "engine": "agent3d",
    "tonemap": "agx",
    "look": "AgX - Medium High Contrast",
    "exposure": 0.08,
    "volume_bounces": 0,
    "water_material": "m_lake",
    "bloom": 0.0,
    "spp": 48
  }
}
```

### Quality & Speed Guidance
- **Fast check**: `size="800x500"`, `spp=16` (~6–10 s per `lodge` frame on CPU).
- **Production still**: `size="1920x1200"`, `spp=64` (~105–160 s per `lodge` frame on CPU).
- **Caustics**: require closed outward-wound glass geometry; tune `caustic_photons` (e.g. `150000`) and `caustic_radius` (e.g. `0.04`) if needed.
- Studio's interactive WebGL preview still uses simplified Three.js shaders (`web/lodge.js` loads `misty_pines.jpg`).
