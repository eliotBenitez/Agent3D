import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from agent3d.model import SUPPORT, parts, recipe, transforms

HERE = Path(__file__).resolve().parents[2]
WORK = HERE / ".runtime"
DEMOS = HERE / "demos"
EXAMPLES = HERE / "examples"
WEB = HERE / "web"
EPS = 1e-5


def require(test, reason):
    if not test:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(report, h, before=None, old=None):
    spec = parts(h)
    require(set(report) == set(spec), "Object set mismatch")
    moves = {}
    for name, (size, center, material) in spec.items():
        obj = report[name]
        require(
            obj["identity"] == [name, ",".join(SUPPORT[name])],
            name + " identity mismatch",
        )
        require(
            obj["materials"]
            and obj["materials"][0][0].startswith(material)
            and obj["points"],
            name + " missing material or geometry",
        )
        for side, sign in enumerate((-1, 1)):
            for k in range(3):
                require(
                    abs(obj["bounds"][side][k] - center[k] - sign * size[k] / 2) < EPS,
                    name + " wrong bounds",
                )
        if before:
            src = before[name]
            for key in ("mesh", "materials"):
                require(src[key] == obj[key], name + " changed " + key)
            factor = (h - 0.04) / (old - 0.04) if name.startswith("leg") else 1
            dz = 0 if name.startswith("leg") else h - old
            for (x, y, z), pt in zip(src["points"], obj["points"], strict=True):
                require(
                    math.dist([x, y, z * factor + dz], pt) < EPS,
                    name + " unintended transform",
                )
            moves[name] = {"z_translation_m": round(dz, 6), "z_scale_ratio": factor}

    def z(name, side):
        return report[name]["bounds"][side][2]

    gaps = {
        "monitor_top": z("base", 0) - z("top", 1),
        "neck_base": z("neck", 0) - z("base", 1),
        "frame_neck": z("frame", 0) - z("neck", 1),
        "screen_frame": report["frame"]["bounds"][0][1]
        - report["display"]["bounds"][1][1],
    }
    for i in range(4):
        gaps[f"floor_leg{i}"] = z(f"leg{i}", 0)
        gaps[f"leg{i}_top"] = z("top", 0) - z(f"leg{i}", 1)
    require(all(abs(v) < EPS for v in gaps.values()), "Contact failure")
    return {"height_m": h, "objects": len(report), "contacts_m": gaps, "changes": moves}


def execute(root, action, height=None, expected=None):
    root = Path(root).resolve()
    root.mkdir(exist_ok=True, parents=True)
    head = root / "history.json"
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require(
            not (root / "assembly.json").exists(), "Use a separate directory for desk"
        )
        hist = json.loads(head.read_text()) if head.exists() else []
        base = len(hist)
        if expected is not None:
            require(expected == base, "Stale revision")
        require(
            (base == 0) == (action == "init"),
            "Create a new project or use an existing revision",
        )

        def source(entry):
            p = root / entry["file"]
            require(sha(p) == entry["sha256"], "Damaged revision")
            return p

        current = hist[-1] if hist else None
        if current:
            source(current)
        if action == "status":
            return current
        if action == "rollback":
            require(base >= 2, "No previous revision")
            target = hist[-2]
            height = target["height_m"]
        elif action == "init":
            height = 0.75
        elif action == "verify":
            height = current["height_m"]
        elif action == "resize":
            require(
                height is not None and 0.45 <= height <= 1.4,
                "Height outside 0.45–1.40 m",
            )
        else:
            raise ValueError(action)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            d = Path(tmp)

            def run(*cmd, input=None):
                p = subprocess.run(
                    cmd,
                    check=False,
                    input=input,
                    text=True,
                    capture_output=True,
                    timeout=60,
                )
                if p.returncode:
                    raise RuntimeError((p.stdout + p.stderr)[-1500:])
                return p.stdout

            def inspect(path):
                from agent3d.glb_tools import inspect_glb

                return inspect_glb(path, solid=False)

            candidate = d / "scene.glb"
            before = None
            if action == "verify":
                return validate(inspect(source(current)), height)
            if action == "rollback":
                shutil.copyfile(source(target), candidate)
                require(sha(candidate) == target["sha256"], "Restore mismatch")
            else:
                from agent3d.glb_tools import read_glb, write_glb

                if action == "init":
                    raw_glb = d / "desk.glb"
                    run(
                        os.getenv("BOB", WORK / "bob/dist/bob-linux-x86_64"),
                        "eval",
                        "--strict",
                        "--scene",
                        "--out",
                        raw_glb,
                        input=recipe(),
                    )
                    gltf, bin_bytes = read_glb(raw_glb)
                    for node in gltf.get("nodes") or []:
                        nm = node.get("name", "")
                        if nm in SUPPORT:
                            node.setdefault("extras", {}).update(
                                {"agent_id": nm, "supported_by": ",".join(SUPPORT[nm])}
                            )
                    write_glb(gltf, bin_bytes, out_path=candidate)
                else:
                    before = inspect(source(current))
                    old = current["height_m"]
                    validate(before, old)
                    gltf, bin_bytes = read_glb(source(current))
                    xforms = transforms(height)
                    for node in gltf.get("nodes") or []:
                        nm = node.get("name", "")
                        if nm in xforms:
                            scale_z, offset_z = xforms[nm]
                            if nm.startswith("leg"):
                                sx, sy, sz = node.get("scale", (1.0, 1.0, 1.0))
                                node["scale"] = [sx, scale_z, sz]
                            else:
                                tx, ty, tz = node.get("translation", (0.0, 0.0, 0.0))
                                # init height is 0.75; glTF Y is Agent3D Z
                                node["translation"] = [tx, ty + (offset_z - (old - 0.75)), tz]
                    write_glb(gltf, bin_bytes, out_path=candidate)
            report = inspect(candidate)
            proof = validate(report, height, before, current and current["height_m"])
            if current:
                source(current)
            name = f"r{base + 1:03}.glb"
            entry = dict(
                revision=base + 1,
                action=action,
                file=name,
                sha256=sha(candidate),
                **proof,
            )
            if action == "rollback":
                entry["restored_from"] = target["revision"]
            candidate.replace(root / name)
            hist.append(entry)
            (d / "history").write_text(json.dumps(hist, indent=2))
            (d / "history").replace(head)
            return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    parser.add_argument(
        "action", choices=["init", "resize", "status", "verify", "rollback"]
    )
    parser.add_argument("--height", type=float)
    parser.add_argument("--expected", type=int)
    print(
        json.dumps(
            execute(
                **{
                    ("root" if k == "project" else k): v
                    for k, v in vars(parser.parse_args()).items()
                }
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
