import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

from agent3d.model import SUPPORT, parts, transforms
from agent3d.platform_utils import file_lock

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
    with file_lock(root / ".lock"):
        require(
            not (root / "assembly.json").exists(), "Use a separate directory for desk"
        )
        hist = json.loads(head.read_text(encoding="utf-8")) if head.exists() else []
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
                    from types import SimpleNamespace
                    from agent3d.glb_tools import write_scene_glb
                    from agent3d.mesh_io import build_mat_dict

                    colors = {"oak": "#c78342", "graphite": "#282e39", "teal": "#168e98"}
                    box_faces = (
                        (0, 2, 1), (0, 3, 2),
                        (4, 5, 6), (4, 6, 7),
                        (0, 1, 5), (0, 5, 4),
                        (2, 3, 7), (2, 7, 6),
                        (1, 2, 6), (1, 6, 5),
                        (3, 0, 4), (3, 4, 7),
                    )
                    objs = []
                    for nm, (dims, center, mat_name) in parts(0.75).items():
                        hx, hy, hz = dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5
                        if nm.startswith("leg"):
                            ox, oy, oz = center[0], center[1], hz
                            trans = (0.0, 0.0, 0.0)
                        else:
                            ox, oy, oz = 0.0, 0.0, 0.0
                            trans = (float(center[0]), float(center[1]), float(center[2]))
                        verts = [
                            (ox - hx, oy - hy, oz - hz),
                            (ox + hx, oy - hy, oz - hz),
                            (ox + hx, oy + hy, oz - hz),
                            (ox - hx, oy + hy, oz - hz),
                            (ox - hx, oy - hy, oz + hz),
                            (ox + hx, oy - hy, oz + hz),
                            (ox + hx, oy + hy, oz + hz),
                            (ox - hx, oy + hy, oz + hz),
                        ]
                        mat_dict = build_mat_dict(mat_name, {"color": colors[mat_name], "metallic": 0.0, "roughness": 0.5})
                        mat_dict["name"] = mat_name
                        objs.append(
                            SimpleNamespace(
                                name=nm,
                                verts=verts,
                                faces=list(box_faces),
                                mat=mat_dict,
                                uvs=[],
                                extras={"agent_id": nm, "supported_by": ",".join(SUPPORT[nm])},
                                shape_keys={},
                                sk_values={},
                                sk_anims={},
                                anim_t=[],
                                anim_r=[],
                                translation=trans,
                                rotation=(1.0, 0.0, 0.0, 0.0),
                            )
                        )
                    write_scene_glb(objs, candidate)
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
            (d / "history").write_text(json.dumps(hist, indent=2), encoding="utf-8")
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
