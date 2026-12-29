"""Three six-second LiDAR studies. Build locally, render only on a Colab GPU."""

import argparse
import itertools
import json
import subprocess
from collections import defaultdict
from math import cos, pi, sin
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh as tm
from trimesh.ray.ray_pyembree import RayMeshIntersector

from agent3d.glb_tools import write_scene_glb, zup_to_gltf
from agent3d.mesh_io import build_mat_dict

CLASSES = {
    "ground": "ffae69",
    "water": "46deff",
    "building": "619dff",
    "vegetation": "8eff98",
    "noise": "ff598d",
}
SHOTS = ("valley", "conflict", "reconstruction")
# name, class, albedo
SURFACES = {
    "rush": ("vegetation", "93a849"),
    "grass": ("vegetation", "407555"),
    "path": ("ground", "b09772"),
    "needles": ("vegetation", "236860"),
    "moss": ("ground", "405d48"),
    "slate": ("ground", "526275"),
    "sand": ("ground", "b6a384"),
    "stone": ("ground", "97a499"),
    "river": ("water", "137489"),
    "bark": ("vegetation", "664932"),
    "pine": ("vegetation", "145751"),
    "tips": ("vegetation", "37916f"),
    "birch": ("vegetation", "8eac41"),
    "leaf": ("vegetation", "507f43"),
    "cedar": ("building", "b87848"),
    "trim": ("building", "192e40"),
    "zinc": ("building", "427085"),
    "brass": ("building", "f7b467"),
    "window": ("building", "ffbc67"),
    "glass": ("building", "356b7d"),
}
ZERO = (0, 0, 0)
HIDDEN = (0, 0, -30)


def box(center, size):
    return tm.creation.box(size).apply_translation(center)


def pebble(center, size, detail=1):
    return (
        tm.creation.icosphere(subdivisions=detail)
        .apply_scale(size)
        .apply_translation(center)
    )


def rod(a, b, radius):
    return tm.creation.cylinder(radius, segment=[a, b], sections=8)


def grid(x, y, z):
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    j = i + x.shape[1]
    return tm.Trimesh(
        np.stack([x, y, z], -1).reshape(-1, 3),
        np.vstack([np.c_[i, i + 1, j], np.c_[j, i + 1, j + 1]]),
        process=False,
    )


def river(x):
    return -1.35 + 0.53 * np.sin(0.83 * x)


def altitude(x, y):
    d = np.abs(y - river(x))
    return (
        np.minimum(0.38, (d - 0.78) * 0.84)
        + 0.035 * np.sin(3 * x + y) * np.cos(4 * y)
        + 0.55 * np.maximum(0, (y - 2) / 2) ** 2 * (1 + 0.45 * np.cos(2 * x))
    )


def landscape():
    rng = np.random.default_rng(42)
    u = rng.uniform
    parts = defaultdict(list)
    x, y = np.meshgrid(np.linspace(-6, 6, 145), np.linspace(-4, 4, 99))
    ground = grid(x, y, altitude(x, y))
    parts["moss"].append(ground)
    parts["river"].append(grid(x, y, 0.012 * np.sin(14 * x + 8 * y) * np.cos(10 * y)))
    for axis, side in [(0, 0), (0, -1), (1, 0), (1, -1)]:
        edge = np.take(ground.vertices.reshape(*x.shape, 3), side, axis=axis)
        if (axis == 0) == (side == -1):
            edge = edge[::-1]
        xx, yy, zz = edge.T
        parts["slate"].append(
            grid(
                np.tile(xx, (2, 1)),
                np.tile(yy, (2, 1)),
                np.array([np.full_like(zz, -0.8), zz]),
            )
        )
    for _ in range(310):
        a = u(-5.9, 5.9)
        b = river(a) + rng.choice([-1, 1]) * u(0.79, 1.25)
        s = u(0.035, 0.14)
        parts[rng.choice(["slate", "stone", "sand"])].append(
            pebble((a, b, altitude(a, b)), (s, s * u(0.6, 1.3), s * u(0.5, 1.25)), 0)
        )
    # Gravel walk following the river and timber landing.
    xx, t = np.meshgrid(np.linspace(-5.96, 5.96, 230), np.linspace(0, 1, 7))
    yy = 0.06 + 0.13 * np.sin(1.7 * xx) + 0.31 * t
    parts["path"].append(grid(xx, yy, altitude(xx, yy) + 0.017))
    for _ in range(510):
        a, b = u(-5.88, 5.88), u(-3.9, 3.8)
        d = abs(b - river(a))
        if abs(a) < 0.52 or d < 0.84 or (0.0 < b < 2.8 and abs(a) < 4.8):
            continue
        z = altitude(a, b)
        for j in range(6):
            dx, dy = u(-0.08, 0.08, 2)
            v = [
                [a + dx - 0.012, b + dy, z - 0.04],
                [a + dx + 0.012, b + dy, z - 0.04],
                [
                    a + 2 * dx,
                    b + 2 * dy,
                    z + u(0.05, 0.17) * (0.65 if d > 1.3 else 1.65),
                ],
            ]
            parts["rush" if d < 1.22 else "grass"].append(
                tm.Trimesh(v, [[0, 1, 2]], process=False)
            )
    # Footbridge with split rails, brass studs and individual sleepers.
    for i, b in enumerate(np.linspace(-2.66, 0.08, 27)):
        parts["cedar"].append(box((0, b, 0.48), (0.9, 0.093, 0.08)))
        for sign in (-1, 1):
            a = 0.39 * sign
            parts["brass"].append(box((a, b, 0.526), (0.019, 0.019, 0.012)))
            if i % 5 == 0:
                parts["trim"].append(box((a, b, 0.66), (0.045, 0.045, 0.58)))
    for a in (-0.39, 0.39):
        for z in (0.41, 0.75, 0.94):
            parts["trim"].append(box((a, -1.29, z), (0.05, 2.85, 0.05)))
    # Glass field station, standing seams and exposed rafters.
    for a, b, k in [(1.65, 1.18, 1), (-3.7, 1.42, 0.74), (-1.68, 2.17, 0.57)]:

        def block(mat, xyz, dims, a=a, b=b, k=k):
            parts[mat].append(
                box(np.array([a, b, 0.46]) + k * np.array(xyz), k * np.array(dims))
            )

        block("slate", (0, 0, -0.15), (2.3, 1.7, 0.32))
        block("glass", (0, 0, 0.62), (1.96, 1.32, 1.2))
        for sign in (-1, 1):
            for i in range(-5, 6):
                block("trim", (i * 0.198, sign * 0.676, 0.64), (0.031, 0.035, 1.28))
                if i in (-4, -3, 3):
                    block(
                        "window",
                        (i * 0.198 + 0.091, sign * 0.669, 0.64),
                        (0.15, 0.018, 1.04),
                    )
            for j in range(14):
                block(
                    "cedar",
                    (sign * 0.998, j * 0.099 - 0.65, 0.62),
                    (0.048, 0.078, 1.22),
                )
        block("trim", (0, 0, 1.24), (2.25, 1.59, 0.1))
        block("zinc", (0, 0, 1.315), (2.26, 1.6, 0.055))
        for i in range(-8, 9):
            block("trim", (i * 0.136, 0, 1.35), (0.015, 1.61, 0.028))
        block("brass", (0, -0.804, 1.302), (2.24, 0.018, 0.022))
        for j in range(3):
            block("cedar", (0.12, -0.79 - 0.09 * j, -0.028 * j), (0.7, 0.11, 0.055))
    # Overhanging branch at the south-west corner of the main roof.
    for a, b in [(-0.36, 0.63), (3.8, 1.6), (-4.8, -0.52), (-3, -3.3)]:
        parts["bark"].append(rod((a, b, 0.32), (a, b, 1.56), 0.083))
        for i in range(12):
            angle = i * 2.4
            end = (a + 0.52 * cos(angle), b + 0.45 * sin(angle), u(1.73, 2.39))
            if i == 0:
                end = (a + 0.82, b - 0.12, 1.88)
            parts["bark"].append(rod((a, b, 1.04 + i * 0.04), end, 0.032))
            for _ in range(14):
                p = np.array(end) + rng.normal(0, 0.115, 3)
                parts["bark"].append(rod(end, p, 0.008))
                for _ in range(5):
                    leaf = pebble(p + rng.normal(0, 0.043, 3), (0.086, 0.042, 0.016), 0)
                    leaf.apply_transform(
                        tm.transformations.rotation_matrix(
                            u(-pi, pi), u(-1, 1, 3), leaf.centroid
                        )
                    )
                    parts[rng.choice(["leaf", "birch"])].append(leaf)
    for a, b in zip(u(-5.65, 5.65, 215), u(-3.65, 3.65, 215)):
        if not (b > 2.91 or abs(a) > 4.69 or (b < -2.98 and abs(a) > 1.9)):
            continue
        if abs(b - river(a)) < 1.26:
            continue
        z = altitude(a, b)
        h = u(0.78, 2.42) * (0.55 if b < 0 else 1)
        parts["bark"].append(rod((a, b, z - 0.1), (a, b, z + 0.72 * h), 0.039))
        for j in range(9):
            angle = np.arange(22) * pi / 11 + j * 1.35
            radius = np.tile([1, 0.54], 11) * h * (0.192 - 0.017 * j) * u(0.8, 1.22, 22)
            layer = np.c_[
                a + radius * np.cos(angle),
                b + radius * np.sin(angle),
                z + h * (0.12 + 0.09 * j + u(-0.039, 0.039, 22)),
            ]
            verts = np.vstack([layer, [a, b, z + h * (0.33 + 0.09 * j)]])
            faces = [[k, (k + 1) % 22, 22] for k in range(22)]
            m = "tips" if j > 6 else ("pine" if j % 2 else "needles")
            parts[m].append(tm.Trimesh(verts, faces, process=False))
    return {m: tm.util.concatenate(ms) for m, ms in parts.items()}


def survey(world, count):
    """First returns of vertical pulses, preserving the hit triangle's semantic class."""
    rng = np.random.default_rng(718)
    origins = rng.uniform([-6, -4, 6], [6, 4, 6], (count, 3))
    scene = tm.util.concatenate(list(world.values()))
    hit = RayMeshIntersector(scene).intersects_first(
        origins, np.tile([0.0, 0.0, -1.0], (count, 1))
    )
    valid = hit >= 0
    hit = hit[valid]
    p = origins[valid]
    n = scene.face_normals[hit]
    p[:, 2] -= np.sum((p - scene.triangles[hit, 0]) * n, axis=1) / n[:, 2]
    labels = np.repeat(
        [SURFACES[m][0] for m in world], [len(g.faces) for g in world.values()]
    )
    returns = {c: p[labels[hit] == c] for c in CLASSES}
    returns["noise"] = rng.uniform(
        [-5, -3, 2.8], [5, 3, 3.5], (max(15, count // 240), 3)
    )
    return returns


def dots(points, radius):
    # Batch octahedra in one indexed primitive per reveal group.
    v = np.r_[np.eye(3), -np.eye(3)]
    f = np.array(
        [
            [0, 1, 2],
            [1, 3, 2],
            [3, 4, 2],
            [4, 0, 2],
            [1, 0, 5],
            [3, 1, 5],
            [4, 3, 5],
            [0, 4, 5],
        ]
    )
    return tm.Trimesh(
        (points[:, None, :] + radius * v).reshape(-1, 3),
        (f + 6 * np.arange(len(points))[:, None, None]).reshape(-1, 3),
        process=False,
    )


def visible(start, end=7):
    # Switch between adjacent frames without a zero-scale (singular) worker transform.
    keys = (
        [(0, ZERO)]
        if start == 0
        else [(0, HIDDEN), (start - 0.001, HIDDEN), (start, ZERO)]
    )
    if end <= 6:
        keys.extend([(end - 0.001, ZERO), (end, HIDDEN)])
    return keys


class Shot:
    def __init__(self, name):
        self.name = name
        self.meshes = []
        self.tracks = []

    def add(self, name, geometry, color, glow=0, motion=None, spin=False):
        material = {"color": "#" + color, "roughness": 0.58, "metallic": 0.04}
        if name in ("river", "glass", "zinc", "trim", "brass"):
            material.update(roughness=0.17, metallic=0.44)
        if glow:
            material.update(emissive="#" + color, emission=glow)
        mat = build_mat_dict(name, {"material": material})
        obj = SimpleNamespace(
            name=name,
            verts=geometry.vertices.tolist(),
            faces=geometry.faces.tolist(),
            mat=mat,
            translation=ZERO,
            rotation=(1, 0, 0, 0),
            uvs=[],
            extras={},
            shape_keys={},
            anim_t=[],
            anim_r=[],
        )
        obj.normals = geometry.vertex_normals
        self.meshes.append(obj)
        if motion:
            obj.translation = motion[0][1]
            self.tracks.append(
                {
                    "name": self.name,
                    "node_name": name,
                    "path": "translation",
                    "times": [t for t, _ in motion],
                    "values": [zup_to_gltf(*p) for _, p in motion],
                }
            )
        if spin:
            self.tracks.append(
                {
                    "name": self.name,
                    "node_name": name,
                    "path": "rotation",
                    "times": [i / 24 for i in range(145)],
                    "values": [
                        [0, sin(i * pi / 6), 0, cos(i * pi / 6)] for i in range(145)
                    ],
                }
            )

    def export(self, out, positions, targets, fov):
        camera = {"at": positions[0][1], "look": targets[0][1], "fov": fov}
        scene = {
            "camera": camera,
            "render": {"engine": "agent3d_gpu", "tonemap": "agx", "bloom": 0.09},
            "world": {
                "top": "#587da0",
                "horizon": "#293d56",
                "bottom": "#10172b",
                "strength": 0.35,
            },
            "lights": [
                {
                    "kind": "area",
                    "at": [-5, -5, 9],
                    "look": [0, 0, 0],
                    "power": 1850,
                    "size": 5,
                    "color": "#ffdcaa",
                },
                {
                    "kind": "area",
                    "at": [4, 5, 7],
                    "look": [0, 0, 1],
                    "power": 1650,
                    "size": 4,
                    "color": "#92dbff",
                },
            ],
        }
        doc = {
            "scene": scene,
            "animation": {
                "camera": {
                    "at": {"keys": positions},
                    "look": {"keys": targets},
                    "fov": fov,
                }
            },
        }
        write_scene_glb(
            self.meshes, out / f"{self.name}.glb", preserve_anims=self.tracks
        )
        (out / f"{self.name}.json").write_text(json.dumps(doc, indent=2) + "\n")


def scan(shot, returns, out):
    # The scanner and all five fan rays move together across the river.
    path = [(0, (-5.4, 0, 4.35)), (6, (5.4, 0, 4.35))]
    shot.add("airframe", box(ZERO, (0.56, 0.36, 0.19)), "e5edf1", motion=path)
    shot.add(
        "scanner", pebble((0, 0, -0.15), (0.135, 0.135, 0.12), 2), "253d54", motion=path
    )
    shot.add("lens", pebble((0, 0, -0.255), (0.073, 0.073, 0.035)), "58faff", 5, path)
    for i, (a, b) in enumerate(
        [(-0.43, -0.34), (0.43, -0.34), (-0.43, 0.34), (0.43, 0.34)]
    ):
        shot.add(f"arm{i}", rod(ZERO, (a, b, 0.04), 0.038), "28364b", motion=path)
        shot.add(
            f"motor{i}", rod((a, b, 0.025), (a, b, 0.13), 0.066), "f5a647", motion=path
        )
        shot.add(
            f"rotor{i}",
            box(ZERO, (0.53, 0.042, 0.016)),
            "a1b0c1",
            motion=[(t, (x + a, b, z + 0.148)) for t, (x, _, z) in path],
            spin=True,
        )
    for i, y in enumerate(np.linspace(-3, 3, 9)):
        shot.add(
            f"beam{i}", rod((0, 0, -0.26), (0, y, -4.43), 0.006), "59eaff", 3, path
        )
    p = np.vstack([v for c, v in returns.items() if c != "noise"])
    for i in range(48):
        x = -5.4 + i * 0.225
        band = p[(p[:, 0] >= x) & (p[:, 0] < x + 0.225)]
        if len(band):
            shot.add(
                f"swath{i}", dots(band, 0.014), "37daff", 1.25, visible((i + 0.5) / 8)
            )
    shot.export(
        out,
        [(0, [-8, -14.2, 9]), (6, [8, -14.6, 10])],
        [(0, [-1, 0, 1.42]), (6, [1, 0, 1.42])],
        34,
    )


def conflict(shot, returns, out):
    roof = returns["building"]
    target = roof[np.linalg.norm(roof - [0.78, 0.395, 1.805], axis=1).argmin()]
    focus = target + [0, 0, 0.048]
    for c in ("vegetation", "building"):
        p = returns[c]
        p = p[np.linalg.norm(p - target, axis=1) < 0.88]
        if len(p):
            shot.add(c + "_hits", dots(p, 0.009), CLASSES[c], 2, visible(1.6))
    ring = tm.creation.torus(0.084, 0.004, major_sections=48, minor_sections=6)
    ring.apply_transform(tm.transformations.rotation_matrix(1.12, [1, 0, 0]))
    shot.add("halo", ring.apply_translation(focus), "ffb12a", 3, visible(1))
    shot.add("return", pebble(focus, (0.035,) * 3, 2), "ffb12a", 6, visible(1))
    for i, c in enumerate(("vegetation", "building")):
        sign = 2 * i - 1
        tip = focus + [sign * 0.46, -0.08, 0.43]
        curve = [
            focus + [sign * 0.46 * t, -0.08 * t, 0.43 * t * (2 - t)]
            for t in np.linspace(0, 1, 20)
        ]
        arc = tm.util.concatenate(
            [rod(a, b, 0.006) for a, b in itertools.pairwise(curve)]
        )
        keys = visible(2.35 + i * 0.55, 5 if i == 0 else 7)
        shot.add(c + "_arc", arc, CLASSES[c], 2, keys)
        shot.add(c + "_vote", pebble(tip, (0.048,) * 3, 2), CLASSES[c], 3, keys)
    shot.export(
        out,
        [
            (0, [1, -5, 4.1]),
            (2.7, (focus + [0.15, -1.96, 0.89]).tolist()),
            (4.8, (focus + [0.55, -2, 0.81]).tolist()),
            (6, [2, -3.5, 3.8]),
        ],
        [
            (0, [0.84, 0.77, 1.4]),
            (2.5, (focus + [0, 0, 0.16]).tolist()),
            (5, (focus + [0, 0, 0.16]).tolist()),
            (6, [0.84, 0.77, 1.4]),
        ],
        32,
    )
    return target.tolist()


def build(out, count=48000):
    out.mkdir(exist_ok=True, parents=True)
    world = landscape()
    returns = survey(world, count)
    report = {"counts": {k: len(v) for k, v in returns.items()}}
    for name in SHOTS:
        shot = Shot(name)
        shot.add("plinth", box((0, 0, -0.89), (12.18, 8.18, 0.23)), "172435")
        shot.add("inlay", box((0, 0, -1.025), (12.12, 8.12, 0.04)), "eeaa51", 0.6)
        shot.add("floor", box((0, 0, -1.22), (100, 100, 0.32)), "101a2b")
        for m, g in world.items():
            c = SURFACES[m][0]
            keys = None
            if name == "reconstruction":
                start = 2.85 + 0.48 * list(CLASSES).index(c)
                keys = [
                    (0, (0, 0, -5)),
                    (start, (0, 0, -5)),
                    (start + 0.48, (0, 0, -0.12)),
                    (start + 0.75, ZERO),
                ]
            shot.add(m, g, SURFACES[m][1], 2 if m == "window" else 0, keys)
        if name == "valley":
            scan(shot, returns, out)
        elif name == "conflict":
            report["roof_return"] = conflict(shot, returns, out)
        else:
            for i, (c, p) in enumerate(returns.items()):
                shot.add(
                    c,
                    dots(p, 0.016),
                    CLASSES[c],
                    1.6,
                    visible(0.5 * i, 2.77 if c == "noise" else 5.32),
                )
            shot.export(
                out,
                [(0, [8, -12.5, 12]), (6, [-5, -14.5, 10])],
                [(0, [0, 0, 0.6]), (6, [0, 0, 0.6])],
                34,
            )
        print(name, len(shot.meshes), flush=True)
    (out / "survey.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def render(out, preview=False):
    from agent3d.animate_native import render_glb_video

    device = subprocess.check_output(["vulkaninfo", "--summary"], text=True)
    if not Path("/content").is_dir() or not any(
        name in device for name in ("Tesla T4", "NVIDIA L4")
    ):
        raise RuntimeError("Select T4 or L4 in Colab")
    fps = 1 if preview else 24
    for name in SHOTS:
        doc = json.loads((out / f"{name}.json").read_text())
        output = out / (name + ("_proof" if preview else "") + ".mp4")
        print(
            render_glb_video(
                out / f"{name}.glb",
                doc,
                output,
                fmt="mp4",
                frames=6 * fps,
                fps=fps,
                size="640x360" if preview else "1280x720",
                spp=6 if preview else 10,
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "preview", "render"))
    parser.add_argument(
        "--out", type=Path, default=Path("renders/lidar_trilogy/scenes")
    )
    args = parser.parse_args()
    if args.action == "build":
        print(build(args.out))
    else:
        render(args.out, args.action == "preview")
