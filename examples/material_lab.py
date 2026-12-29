"""Generate paired CPU / hybrid Vulkan stills and measure scene-linear agreement."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from agent3d import DEMOS
from agent3d.sdk import Scene


def material_lab():
    objects = {
        "floor": {
            "shape": ["box", 30, 30, 0.1],
            "at": [0, 0, -0.05],
            "material": {"color": "#343844", "roughness": 0.32},
        },
        "wall": {"shape": ["box", 30, 0.2, 8], "at": [0, 3.8, 3.9], "color": "#252a36"},
        "base": {
            "shape": ["box", 1.3, 1.3, 0.24],
            "at": [-1.42, 0, 0.12],
            "material": {"color": "#171c27", "metallic": 0.65, "roughness": 0.28},
        },
        "trim": {
            "shape": ["box", 1.31, 1.31, 0.025],
            "at": [-1.42, 0, 0.165],
            "material": {"color": "#dba56b", "metallic": 0.85, "roughness": 0.23},
        },
        "stone": {"shape": ["sphere", 0.59], "at": [-1.42, 0, 0.83]},
        "metal": {"shape": ["box", 1.06, 1.06, 1.22], "at": [0, 0, 0.85], "rotate": [0, 0, -23]},
        "film": {"shape": ["sphere", 0.59], "at": [1.42, 0, 0.83]},
    }
    mods = {
        name: [
            {"key": "round", "type": "bevel", "segments": 5, "width": w},
            {"key": "copies", "type": "array", "count": 3, "offset": [1.42, 0, 0]},
            {"key": "normal", "type": "weighted_normal"},
        ]
        for name, w in [("base", 0.04), ("trim", 0.009)]
    }
    mods["metal"] = [
        {"key": "round", "type": "bevel", "width": 0.14, "segments": 2},
        {"key": "form", "type": "subdivision", "levels": 3},
        {"key": "spin", "type": "twist", "angle": 58},
    ]
    graphs = {
        "stone": {
            "resolution": 512,
            "nodes": {
                "grain": {"type": "noise", "scale": [3, 4, 6], "detail": 6},
                "bands": {
                    "type": "color_ramp",
                    "factor": "grain",
                    "stops": [
                        [0, "#040e1c"],
                        [0.38, "#215463"],
                        [0.47, "#6fb9b1"],
                        [0.49, "#f3d9ac"],
                        [0.51, "#b78952"],
                        [0.53, "#184657"],
                        [0.63, "#102433"],
                        [0.79, "#588687"],
                        [1, "#e8c185"],
                    ],
                },
                "relief": {"type": "bump", "height": "grain", "strength": 0.012},
                "stone": {
                    "type": "principled",
                    "color": "bands",
                    "roughness": 0.27,
                    "clearcoat": 0.5,
                    "bump": "relief",
                },
            },
            "output": "stone",
        },
        "metal": {
            "nodes": {
                "brass": {
                    "type": "principled",
                    "color": "#e7a260",
                    "metallic": 0.94,
                    "roughness": 0.32,
                    "anisotropy": 0.65,
                }
            },
            "output": "brass",
        },
        "film": {
            "nodes": {
                "film": {
                    "type": "principled",
                    "color": "#515175",
                    "metallic": 0.6,
                    "roughness": 0.22,
                    "clearcoat": 0.42,
                    "iridescence": 1,
                    "thickness": 620,
                }
            },
            "output": "film",
        },
    }
    return {
        "mode": "solid",
        "objects": objects,
        "modifiers": mods,
        "shader_nodes": graphs,
        "scene": {
            "camera": {"at": [1.3, -7.4, 2.7], "look": [0, 0, 0.75], "fov": 23},
            "render": {"engine": "agent3d", "tonemap": "agx", "exposure": 0},
            "world": {"color": "#b3c9f8", "strength": 0.22},
            "lights": [
                {
                    "kind": "area",
                    "at": p,
                    "look": [0, 0, 0.7],
                    "size": size,
                    "power": power,
                    "color": c,
                }
                for p, size, power, c in [
                    ([-2, -2, 4], 2.2, 220, "#fff3db"),
                    ([2, 1.6, 3], 1.7, 240, "#c9ddff"),
                    ([-0.4, 2, 2], 1, 90, "#ffb678"),
                ]
            ],
        },
    }


def measure(draft, out, prefix, size, spp, camera=None):
    report = draft.compare_backends(size=size, spp=spp, camera=camera)
    report.update(size=size, spp=spp)
    for backend in ("cpu", "gpu"):
        filename = prefix + backend + ".png"
        shutil.copyfile(report[backend]["file"], out / filename)
        report[backend]["file"] = filename
    diff = prefix + "difference.png"
    shutil.copyfile(report["difference_x8"], out / diff)
    report["difference_x8"] = diff
    print(prefix or "materials", json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lodge", action="store_true", help="Also compare the three lodge views")
    args = parser.parse_args()
    out = Path(__file__).resolve().parents[1] / "renders" / "material_lab"
    out.mkdir(exist_ok=True, parents=True)
    path = out / "report.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    with tempfile.TemporaryDirectory() as d, Scene(d) as scene:
        scene.apply(material_lab())
        with scene.session() as draft:
            report = measure(draft, out, "", (800, 450), 24)
    if args.lodge:
        from lodge_photo import VIEWS

        source = DEMOS / "lodge"
        with tempfile.TemporaryDirectory() as d, Scene(d) as scene:
            manifest = source / "assembly.json"
            latest = json.loads(manifest.read_text())[-1]
            shutil.copyfile(manifest, Path(d) / manifest.name)
            shutil.copyfile(source / latest["file"], Path(d) / latest["file"])
            with scene.session(expected=latest["revision"]) as draft:
                report["lodge_revision"] = latest["revision"]
                report["lodge"] = {
                    name: measure(draft, out, name + "-", (400, 250), 6, VIEWS[name])
                    for name in ("deck", "lake", "dock")
                }
    elif "lodge" in previous:
        report["lodge"] = previous["lodge"]
        report["lodge_revision"] = previous["lodge_revision"]
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
