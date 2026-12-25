"""Simulate the production line, then bake the free-body poses into a Studio revision."""

import argparse
import json
import math
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from agent3d.animate import _quat_to_euler_xyz
from agent3d.assembly import execute_scene
from agent3d.factory_drives import sample
from agent3d.factory_physics import FPS, body_name, simulate
from agent3d.glb_tools import quat_mul, quat_rotate

if __package__:
    from .factory import BELT, FEED, INDEX, STEEL, TEST, build, motion
else:
    from factory import BELT, FEED, INDEX, STEEL, TEST, build, motion


def prepare():
    doc = build()
    doc["animation"]["clips"][0]["name"] = "contacts"
    objects = doc["objects"]
    # A thin indexing pallet bridges the roller gaps. Lower the roller bed to
    # preserve the transfer height, then return the unloaded pallet.
    for i in range(34):
        for _, pos in objects[f"line_roller_{i}"]["animate"]["move"]["keys"]:
            pos[2] -= 0.04
    objects["feed_bed"]["at"][2] -= 0.04
    pallet = [(t, (x, BELT, 0.70)) for t, x in INDEX]
    pallet += [(15.65, (TEST, BELT, 0.70)), (18.6, (FEED, BELT, 0.70))]
    objects["line_pallet"] = {
        "shape": ["box", 1.14, 1.03, 0.04],
        "at": [0, 0, 0],
        "group": "line",
        "color": STEEL,
        "metallic": 0.75,
        "animate": motion(pallet),
    }
    for side in range(2):
        for part in ("pad", "jaw"):
            for t, pos in objects[f"loader_{part}_{side}"]["animate"]["move"]["keys"]:
                if 1 <= t <= 4.8:
                    pos[0] += (-1 if side == 0 else 1) * 0.01395
    # Tool parts share the same motion object within each assembly.
    tip = objects["installer_tip"]["animate"]["move"]["keys"]
    tip[0][1][2] = tip[-1][1][2] = 2.46
    tip.insert(1, [7, [4.22, BELT, 2.46]])
    tip[2][1][2] -= 0.00065
    for t, pos in objects["press_pad"]["animate"]["move"]["keys"]:
        if 7.8 < t < 8.3:
            pos[2] -= 0.002
    return doc


def linear(values):
    # Remove redundant samples at rest. Keep both ends of each dwell.
    rounded = np.round(values, 6)
    changes = np.any(rounded[1:] != rounded[:-1], axis=1)
    keep = np.r_[True, changes] | np.r_[changes, True]
    return {
        "ease": "linear",
        "keys": [[round(int(i) / FPS, 8), rounded[i].tolist()] for i in np.flatnonzero(keep)],
    }


def bake(doc, frames):
    times = np.arange(doc["animation"]["frames"] + 1) / FPS
    objects = doc["objects"]
    shell = sample(objects["bot_shell"], times)
    head = sample(objects["bot_head"], times)
    for name, obj in objects.items():
        if obj["group"] != "bot":
            continue
        part = body_name(name)
        positions = sample(obj, times)
        rotations = np.zeros_like(positions)
        if "rotate" in obj["animate"]:
            rotations = sample(obj, times, "rotate")
        # Retain blinking and arm swing relative to the simulated parent.
        if name.startswith("bot_eye"):
            offsets = positions - head
        elif name.startswith(("bot_sleeve", "bot_hand")):
            offsets = positions - shell
        else:
            offsets = np.zeros_like(positions)
        for i, frame in enumerate(frames):
            pos, q = frame[part]
            positions[i] = pos + quat_rotate(q, offsets[i])
            angle = math.radians(rotations[i, 0]) / 2
            rotations[i] = _quat_to_euler_xyz(quat_mul(q, (math.cos(angle), math.sin(angle), 0, 0)))
        obj["animate"] = {"move": linear(positions), "rotate": linear(rotations)}
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--expected", type=int, default=0)
    parser.add_argument(
        "--benchmark", type=Path, help="Also run convergence and low-friction trials; write JSON"
    )
    args = parser.parse_args()
    doc = prepare()
    frames, report = simulate(doc)
    forces = report.pop("frame_peak_N")
    print(json.dumps(report, indent=2))
    if args.benchmark:
        trials = {"nominal": report}
        for name, settings in [
            ("coarse", {"substeps": 12}),
            ("fine", {"substeps": 48}),
            ("slippery_grip", {"grip": 0.005}),
            ("slippery_feet", {"traction": 0.1}),
        ]:
            poses, stats = simulate(doc, **settings)
            stats.pop("frame_peak_N")
            stats["max_body_delta_mm"] = 1000 * max(
                math.dist(a["robot"][0], b["robot"][0]) for a, b in zip(frames, poses)
            )
            trials[name] = stats
        args.benchmark.write_text(
            json.dumps(
                {"mujoco": mj.__version__, "trials": trials, "fps": FPS, "nominal_frame_peak_N": forces},
                indent=2,
            )
            + "\n"
        )
    if not report["passed"]:
        raise RuntimeError("Contact checks failed; refusing to publish this run")
    start = time.perf_counter()
    result = execute_scene(args.project, "apply", bake(doc, frames), expected=args.expected)
    print(
        result["file"],
        len(result["geometry"]),
        "parts, bake + Bob + verification",
        round(time.perf_counter() - start, 3),
        "s",
    )


if __name__ == "__main__":
    main()
