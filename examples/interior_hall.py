"""Generate the heavy multi-light interior hall benchmark scene (projects/interior_hall)."""

from __future__ import annotations

import shutil
from pathlib import Path

from agent3d.sdk import Scene

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT / "projects" / "interior_hall"


def interior_hall_doc() -> dict:
    objects: dict[str, dict] = {
        # Shell: enclosed hall 10m wide (x: -5..5), 12m deep (y: -6..6), 4.0m high (z: 0..4)
        "floor": {
            "shape": ["box", 10.4, 12.4, 0.2],
            "at": [0.0, 0.0, -0.1],
            "material": {"color": "#8b8378", "roughness": 0.42},
        },
        "ceiling": {
            "shape": ["box", 10.4, 12.4, 0.2],
            "at": [0.0, 0.0, 4.1],
            "material": {"color": "#d6d1c9", "roughness": 0.78},
        },
        "back_wall": {
            "shape": ["box", 10.4, 0.2, 4.4],
            "at": [0.0, 6.1, 2.0],
            "material": {"color": "#d2cdc4", "roughness": 0.8},
        },
        "front_wall": {
            "shape": ["box", 10.4, 0.2, 4.4],
            "at": [0.0, -6.1, 2.0],
            "material": {"color": "#c9c4bc", "roughness": 0.8},
        },
        # Saturated terracotta & teal walls for strong color bleeding
        "left_wall": {
            "shape": ["box", 0.2, 12.4, 4.4],
            "at": [-5.1, 0.0, 2.0],
            "material": {"color": "#b84f36", "roughness": 0.75},
        },
        "right_wall": {
            "shape": ["box", 0.2, 12.4, 4.4],
            "at": [5.1, 0.0, 2.0],
            "material": {"color": "#2f6e73", "roughness": 0.75},
        },
        # Partition wall with central doorway alcove separating front and back rooms
        "part_left": {
            "shape": ["box", 3.6, 0.28, 4.0],
            "at": [-3.2, 1.4, 2.0],
            "material": {"color": "#cbc5ba", "roughness": 0.76},
        },
        "part_right": {
            "shape": ["box", 3.6, 0.28, 4.0],
            "at": [3.2, 1.4, 2.0],
            "material": {"color": "#cbc5ba", "roughness": 0.76},
        },
        "part_lintel": {
            "shape": ["box", 3.2, 0.28, 1.0],
            "at": [0.0, 1.4, 3.5],
            "material": {"color": "#bfb8ab", "roughness": 0.76},
        },
        # Recessed ceiling beams (canopy feel)
        "beam_1": {
            "shape": ["box", 10.0, 0.35, 0.35],
            "at": [0.0, -3.0, 3.82],
            "material": {"color": "#4f463e", "roughness": 0.55},
        },
        "beam_2": {
            "shape": ["box", 10.0, 0.35, 0.35],
            "at": [0.0, -0.5, 3.82],
            "material": {"color": "#4f463e", "roughness": 0.55},
        },
        "beam_3": {
            "shape": ["box", 10.0, 0.35, 0.35],
            "at": [0.0, 3.0, 3.82],
            "material": {"color": "#4f463e", "roughness": 0.55},
        },
        # Hero glossy table in front hall
        "table_top": {
            "shape": ["box", 2.8, 1.25, 0.08],
            "at": [0.0, -0.9, 0.78],
            "material": {"color": "#262321", "roughness": 0.14, "metallic": 0.05},
        },
        "table_leg_l": {
            "shape": ["box", 0.12, 1.0, 0.74],
            "at": [-1.15, -0.9, 0.37],
            "material": {"color": "#1e1f24", "metallic": 0.7, "roughness": 0.32},
        },
        "table_leg_r": {
            "shape": ["box", 0.12, 1.0, 0.74],
            "at": [1.15, -0.9, 0.37],
            "material": {"color": "#1e1f24", "metallic": 0.7, "roughness": 0.32},
        },
        # Brushed metal sculpture + matte sphere + plinths
        "sculpture_base": {
            "shape": ["box", 0.7, 0.7, 0.12],
            "at": [-0.55, -0.9, 0.88],
            "material": {"color": "#1d2028", "metallic": 0.5, "roughness": 0.3},
        },
        "sculpture_orb": {
            "shape": ["sphere", 0.34],
            "at": [-0.55, -0.9, 1.28],
            "material": {"color": "#e2b274", "metallic": 0.96, "roughness": 0.24},
        },
        "matte_orb": {
            "shape": ["sphere", 0.30],
            "at": [0.55, -0.9, 1.12],
            "material": {"color": "#dcd8d2", "roughness": 0.82},
        },
        # Back room pedestal & accent sculpture (visible through doorway)
        "back_plinth": {
            "shape": ["box", 0.9, 0.9, 0.95],
            "at": [0.0, 3.9, 0.475],
            "material": {"color": "#dad4ca", "roughness": 0.7},
        },
        "back_orb": {
            "shape": ["sphere", 0.42],
            "at": [0.0, 3.9, 1.37],
            "material": {"color": "#94b5bf", "metallic": 0.88, "roughness": 0.22},
        },
        # Glass partition screen near left wall
        "glass_frame": {
            "shape": ["box", 0.08, 0.08, 2.6],
            "at": [-2.2, 0.3, 1.3],
            "material": {"color": "#20242c", "metallic": 0.8, "roughness": 0.3},
        },
        "glass_pane": {
            "shape": ["box", 1.1, 0.04, 2.4],
            "at": [-2.75, 0.3, 1.25],
            "material": {
                "color": "#e8f4f5",
                "roughness": 0.06,
                "transmission": 0.95,
                "ior": 1.5,
            },
        },
        # Column / alcove pillar on right side
        "pillar_r": {
            "shape": ["box", 0.55, 0.55, 4.0],
            "at": [2.7, -0.6, 2.0],
            "material": {"color": "#d1ccc3", "roughness": 0.72},
        },
    }

    # 6 ceiling emissive panels
    for idx, (ex, ey) in enumerate([
        (-2.6, -2.8), (2.6, -2.8),
        (-2.6, -0.3), (2.6, -0.3),
        (-2.3, 3.7), (2.3, 3.7),
    ]):
        objects[f"panel_{idx}"] = {
            "shape": ["box", 1.2, 0.65, 0.06],
            "at": [ex, ey, 3.95],
            "material": {"color": "#fff4e2", "emissive": "#fff0d6", "emission": 6.5},
        }

    # 16 analytic lights (schema limit) + 6 emissive panels = 22 light sources!
    lights: list[dict] = []
    # 10 recessed ceiling point lights across front & back rooms
    for lx, ly in [
        (-3.2, -3.2), (-1.1, -3.2), (1.1, -3.2), (3.2, -3.2),
        (-2.2, -0.2), (0.0, -0.2), (2.2, -0.2),
        (-2.4, 3.9), (0.0, 3.9), (2.4, 3.9),
    ]:
        warm = "#ffe4c0" if ly < 2.0 else "#d8e9ff"
        pwr = 60.0 if ly < 2.0 else 72.0
        lights.append(
            {"kind": "point", "at": [lx, ly, 3.55], "power": pwr, "size": 0.16, "color": warm}
        )
    # 4 wall sconces on terracotta & teal walls
    for idx, (sx, sy, col) in enumerate([
        (-4.75, -1.6, "#ffd2a6"),
        (-4.75, 3.6, "#ffd2a6"),
        (4.75, -1.6, "#b8e6e8"),
        (4.75, 3.6, "#b8e6e8"),
    ]):
        lights.append(
            {"kind": "point", "at": [sx, sy, 2.25], "power": 42.0, "size": 0.14, "color": col}
        )
    # 2 window area lights near the left & right side corners
    lights.append(
        {
            "kind": "area",
            "at": [-4.6, -4.2, 2.4],
            "look": [0.5, -0.6, 1.0],
            "power": 180.0,
            "size": 1.6,
            "color": "#fff1d8",
        }
    )
    lights.append(
        {
            "kind": "area",
            "at": [4.6, 0.2, 2.3],
            "look": [-0.5, 1.2, 1.2],
            "power": 140.0,
            "size": 1.5,
            "color": "#cce4ff",
        }
    )

    return {
        "mode": "solid",
        "params": {},
        "objects": objects,
        "scene": {
            "camera": {
                "at": [0.85, -5.25, 1.85],
                "look": [-0.1, 0.6, 1.35],
                "fov": 48,
            },
            "world": {"color": "#1a202c", "strength": 0.08},
            "lights": lights,
            "render": {"engine": "agent3d_gpu", "tonemap": "agx", "exposure": 0.15},
        },
    }


def build(out_dir: Path = PROJECT) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Scene(out_dir) as scene:
        scene.apply(interior_hall_doc())
    print(f"Built {out_dir}")
    return out_dir


if __name__ == "__main__":
    build()
