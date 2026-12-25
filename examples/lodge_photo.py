"""Render the latest lodge revision with the Agent3D CPU renderer."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from agent3d import DEMOS, sha
from agent3d.hybrid import render_blend_photo

VIEWS = {
    "lake": None,
    "deck": {
        "at": [3.68, -4.65, 2.56],
        "look": [2.03, -1.35, 2.02],
        "fov": 32.18,
        "focus": 3.58,
        "aperture": 0.0111,
    },
    "dock": {
        "at": [-1.04, -11.44, 1.2],
        "look": [-0.74, -7.2, 0.53],
        "fov": 28.68,
        "focus": 2.72,
        "aperture": 0.0126,
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", choices=VIEWS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", default="1920x1200")
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--project", type=Path, default=DEMOS / "lodge")
    parser.add_argument("--revision", type=int, help="Render a saved revision with its own lighting")
    parser.add_argument("--exposure-bias", type=float, help="Override the camera preset in EV")
    args = parser.parse_args()
    history = json.loads((args.project / "assembly.json").read_text())
    if args.revision is not None and not 1 <= args.revision <= len(history):
        parser.error("Unknown revision")
    revision = history[-1 if args.revision is None else args.revision - 1]
    path = args.project / revision["file"]
    if sha(path) != revision["sha256"]:
        parser.error("Damaged revision")
    doc = revision["spec"]
    if doc["scene"]["render"]["engine"] != "agent3d":
        parser.error("Expected an Agent3D photo scene")
    camera = VIEWS[args.view] or doc["scene"]["camera"]
    if args.exposure_bias is not None:
        camera = dict(camera, exposure_bias=args.exposure_bias)
    start = perf_counter()
    info = render_blend_photo(
        path, doc, args.output, args.size, args.spp, camera=camera, timeout=1200
    )
    print(
        f"{info['engine']} {args.view} {args.size} {args.spp} spp · {perf_counter() - start:.1f} s"
    )


if __name__ == "__main__":
    main()
