"""Typed Bob-Pipe compiler. Local solid recipes and rigid parent frames."""

import math
import re
from copy import deepcopy

from agent3d.desk import require
from agent3d.animate import compile_scene_script, validate_anim
from agent3d.geo_nodes import validate_geo_nodes
from agent3d.graph import check_id
from agent3d.hybrid import validate_hybrid
from agent3d.materials import emit_material, validate_scene_cfg

SIDE_NORMALS = {
    "top": (0, 0, 1),
    "bottom": (0, 0, -1),
    "front": (0, -1, 0),
    "back": (0, 1, 0),
    "left": (-1, 0, 0),
    "right": (1, 0, 0),
}

SIDE_ROT = {
    "top": [0, 0, 0],
    "bottom": [0, 0, 0],
    "left": [0, 90, 0],
    "right": [0, 90, 0],
    "front": [90, 0, 0],
    "back": [90, 0, 0],
}


def mul(a, b):
    w, x, y, z = a
    r, i, j, k = b
    return [
        w * r - x * i - y * j - z * k,
        w * i + x * r + y * k - z * j,
        w * j - x * k + y * r + z * i,
        w * k + x * j - y * i + z * r,
    ]


def rotate(q, v):
    return mul(mul(q, [0, *v]), [q[0], *(-x for x in q[1:])])[1:]


def orientation(angles):
    q = [1, 0, 0, 0]
    for i, angle in enumerate(angles):
        t = math.radians(angle) / 2
        a = [math.cos(t), 0, 0, 0]
        a[i + 1] = math.sin(t)
        q = mul(a, q)
    return q


def make_resolvers(params):
    """Build canonical (num, vec) scalar and vector resolvers over a params dict."""

    def num(x):
        if isinstance(x, str) and x.startswith("$"):
            x = params.get(x[1:])
        require(
            type(x) in (float, int) and -1000 <= x <= 1000,
            "Invalid scalar or parameter",
        )
        return x

    def vec(x, n=3):
        require(isinstance(x, list) and len(x) == n, f"Expected {n} numbers")
        return [num(v) for v in x]

    return num, vec


def compile_doc(doc):
    require(
        set(doc)
        <= {
            "mode",
            "params",
            "objects",
            "animation",
            "rigs",
            "scene",
            "imports",
            "geo_nodes",
            "blender_ops",
        },
        "Unknown document field",
    )
    params = doc.get("params", {})
    items = doc.get("objects")
    imports = doc.get("imports") or {}
    geo_nodes = doc.get("geo_nodes") or {}
    require(
        isinstance(params, dict)
        and isinstance(items, dict)
        and isinstance(imports, dict)
        and isinstance(geo_nodes, dict)
        and 1 <= len(items) + len(imports) + len(geo_nodes) <= 1024,
        "Expected 1..1024 solids, imports, or geo_nodes",
    )

    num, vec = make_resolvers(params)
    for key, v in params.items():
        check_id(key)
        require(type(v) in (int, float), "Expected numeric parameter")
        num(v)

    def count(x):
        x = num(x)
        require(type(x) == int and 1 <= x <= 64, "Expected count 1..64")
        return x

    def shape(spec):
        require(
            isinstance(spec, list) and spec and isinstance(spec[0], str),
            "Expected shape array",
        )
        kind, *args = spec
        if kind == "extrude":
            require(
                len(args) in (2, 3)
                and isinstance(args[0], list)
                and 3 <= len(args[0]) <= 128,
                "Expected polygon and height",
            )
            outer = [tuple(vec(p, 2)) for p in args[0]]
            if isinstance(args[1], list):
                z0, z1 = vec(args[1], 2)
                require(z1 > z0, "Expected z1 > z0")
                span = f"z0={z0},z1={z1}"
            else:
                h = num(args[1])
                require(h > 0, "Nonpositive dimension")
                span = str(h)
            holes_expr = ""
            if len(args) == 3 and args[2]:
                require(
                    isinstance(args[2], list) and len(args[2]) <= 32,
                    "Expected up to 32 holes",
                )
                holes = []
                for hole in args[2]:
                    require(
                        isinstance(hole, list) and 3 <= len(hole) <= 128,
                        "Expected hole polygon",
                    )
                    holes.append([tuple(vec(p, 2)) for p in hole])
                holes_expr = f",holes={holes}"
            return f"extrude2d({outer},{span}{holes_expr})"
        if kind == "revolve":
            require(
                len(args) == 1
                and isinstance(args[0], list)
                and 3 <= len(args[0]) <= 128,
                "Expected revolve profile points",
            )
            pts = [tuple(vec(p, 2)) for p in args[0]]
            require(
                all(r >= 0 for r, _ in pts) and any(r > 0 for r, _ in pts),
                "Expected non-negative radii in revolve",
            )
            return f"revolve({pts},segs=64)"
        if kind == "loft":
            require(
                len(args) == 1
                and isinstance(args[0], list)
                and 2 <= len(args[0]) <= 32,
                "Expected 2..32 loft sections",
            )
            sections = []
            for sec in args[0]:
                require(
                    isinstance(sec, list)
                    and len(sec) == 2
                    and isinstance(sec[1], list)
                    and 3 <= len(sec[1]) <= 64,
                    "Expected [z, polygon] loft section",
                )
                sections.append((num(sec[0]), [tuple(vec(p, 2)) for p in sec[1]]))
            return f"loft({sections},segs=32)"
        if kind == "tube":
            require(
                len(args) == 2
                and isinstance(args[0], list)
                and 2 <= len(args[0]) <= 64,
                "Expected tube path and radius",
            )
            pts = [tuple(vec(p, 3)) for p in args[0]]
            if isinstance(args[1], list):
                radii = vec(args[1], len(pts))
                require(all(r > 0 for r in radii), "Nonpositive tube radius")
                r_expr = str(radii)
            else:
                r = num(args[1])
                require(r > 0, "Nonpositive tube radius")
                r_expr = str(r)
            return f"tube({pts},{r_expr},segs=16)"
        if kind == "arc_tube":
            require(len(args) == 6, "Expected [arc_tube, center, rx, rz, start, end, r]")
            ctr = tuple(vec(args[0], 3))
            rx, rz, st, en, r = (num(args[i]) for i in range(1, 6))
            require(rx > 0 and rz > 0 and r > 0, "Nonpositive arc_tube dimension")
            return f"arc_tube({ctr},{rx},{rz},start={st},end={en},r={r},segs=24)"
        if kind == "join":
            require(
                len(args) == 1
                and isinstance(args[0], list)
                and 2 <= len(args[0]) <= 16,
                "Expected 2..16 sub-shapes in join",
            )
            parts = []
            for sub in args[0]:
                if isinstance(sub, dict):
                    parts.append(recipe(sub))
                else:
                    parts.append(shape(sub))
            return f"join({','.join(parts)})"
        if kind == "sweep":
            require(
                len(args) in (2, 3)
                and isinstance(args[0], list)
                and 3 <= len(args[0]) <= 64
                and isinstance(args[1], list)
                and 2 <= len(args[1]) <= 64,
                "Expected [sweep, profile2d, path3d, opts?]",
            )
            prof = [tuple(vec(p, 2)) for p in args[0]]
            path = [tuple(vec(p, 3)) for p in args[1]]
            opts = args[2] if len(args) == 3 else {}
            require(
                isinstance(opts, dict)
                and set(opts) <= {"spline", "scale_end", "twist", "closed"},
                "Unknown sweep option",
            )
            if "spline" in opts:
                sp_n = count(opts["spline"])
                path_expr = f"spline({path},n={sp_n})"
            else:
                path_expr = str(path)
            s_args = [str(prof), path_expr]
            if "scale_end" in opts:
                se = num(opts["scale_end"])
                require(se > 0, "Expected positive scale_end")
                s_args.append(f"scale_end={se}")
            if "twist" in opts:
                s_args.append(f"twist={num(opts['twist'])}")
            if opts.get("closed"):
                s_args.append("closed=true")
            return f"sweep({','.join(s_args)})"
        if kind == "sheet":
            require(
                len(args) in (2, 3)
                and isinstance(args[0], list)
                and 2 <= len(args[0]) <= 32,
                "Expected [sheet, rows3d, thickness, wrap_u?]",
            )
            rows = []
            row_len = None
            for row in args[0]:
                require(isinstance(row, list) and 2 <= len(row) <= 32, "Expected grid row")
                if row_len is None:
                    row_len = len(row)
                require(len(row) == row_len, "Sheet rows must have equal length")
                rows.append([tuple(vec(p, 3)) for p in row])
            t = num(args[1])
            require(t > 0, "Expected positive sheet thickness")
            wrap = args[2] if len(args) == 3 else False
            require(isinstance(wrap, bool), "Expected boolean wrap_u")
            return f"sheet({rows},t={t},wrap_u={'true' if wrap else 'false'})"
        if kind == "gear":
            require(len(args) in (3, 4), "Expected [gear, teeth, module, h, bore?]")
            teeth = num(args[0])
            require(type(teeth) == int and 6 <= teeth <= 120, "Gear teeth must be 6..120")
            mod = num(args[1])
            h = num(args[2])
            require(mod > 0 and h > 0, "Nonpositive gear dimension")
            bore = num(args[3]) if len(args) == 4 else 0
            require(bore >= 0, "Negative gear bore")
            return f"gear({teeth},module={mod},h={h},bore={bore})"
        if kind == "thread":
            require(len(args) == 4, "Expected [thread, r_minor, r_major, pitch, turns]")
            r0, r1, pitch, turns = (num(args[i]) for i in range(4))
            require(0 < r0 < r1 and pitch > 0 and 1 <= turns <= 32, "Invalid thread dimensions")
            return f"thread({r0},{r1},{pitch},turns={turns},segs=24)"
        if kind == "text3d":
            require(len(args) == 3, "Expected [text3d, text, size, depth]")
            txt, size, depth = args
            require(
                isinstance(txt, str)
                and 1 <= len(txt) <= 32
                and bool(re.fullmatch(r"[A-Za-z0-9 ._:\-+/()!?&]+", txt)),
                "Unsupported text3d characters",
            )
            sz, dp = num(size), num(depth)
            require(sz > 0 and dp > 0, "Nonpositive text3d dimension")
            return f'text3d("{txt}",size={sz},depth={dp})'
        sizes = {"box": 3, "cylinder": 2, "sphere": 1, "cone": 3, "torus": 2}
        require(kind in sizes, "Unknown solid " + kind)
        values = vec(args, sizes[kind])
        require(
            all(
                v > 0 or (kind == "cone" and i == 1 and v == 0)
                for i, v in enumerate(values)
            ),
            "Nonpositive dimension",
        )
        name = "cyl" if kind == "cylinder" else kind
        return (
            name
            + "("
            + ",".join(map(str, values))
            + (")" if kind == "box" else ",segs=64)")
        )

    def recipe(item):
        code = shape(item.get("shape"))
        ops = item.get("ops", [])
        require(isinstance(ops, list) and len(ops) <= 64, "Too many operations")
        copies = 1
        for op in ops:
            require(isinstance(op, dict), "Expected operation")
            k = op.get("op")
            allowed = {"op"}
            if k in ("cut", "add", "intersect"):
                allowed.update(["shape", "at", "rotate", "ring", "line"])
                tool = shape(op.get("shape"))
                if "rotate" in op:
                    tool = f"({tool} | rot{tuple(vec(op['rotate']))})"
                a = vec(op.get("at", [0, 0, 0]))
                require(not ("ring" in op and "line" in op), "Choose one pattern")
                if "ring" in op:
                    n, r = vec(op["ring"], 2)
                    n = count(n)
                    positions = [
                        (
                            a[0] + r * math.cos(i * math.tau / n),
                            a[1] + r * math.sin(i * math.tau / n),
                            a[2],
                        )
                        for i in range(n)
                    ]
                elif "line" in op:
                    n, *step = vec(op["line"], 4)
                    positions = [
                        tuple(v + i * d for v, d in zip(a, step))
                        for i in range(count(n))
                    ]
                else:
                    positions = tuple(a)
                expr = f"{k}({tool},at={positions})"
            elif k == "bevel":
                allowed.update(["edges", "width", "segments"])
                edges = op.get("edges", "all")
                require(
                    edges
                    in (
                        "vertical",
                        "horizontal",
                        "top_rim",
                        "bottom_rim",
                        "outer_rim",
                        "rim",
                        "convex",
                        "all",
                    ),
                    "Unknown edge selector",
                )
                width = num(op.get("width"))
                require(width > 0, "Expected positive width")
                expr = f"bevel({edges},{width},segs={count(op.get('segments', 1))})"
            elif k in ("move", "rot"):
                allowed.add("xyz")
                expr = k + str(tuple(vec(op.get("xyz"))))
            elif k == "scale":
                allowed.add("xyz")
                sx, sy, sz = vec(op.get("xyz"))
                require(sx > 0 and sy > 0 and sz > 0, "Expected positive scale")
                expr = f"scale({sx},{sy},{sz})"
            elif k == "shell":
                allowed.update(["thickness", "open_top"])
                t = num(op.get("thickness"))
                require(t > 0, "Expected positive thickness")
                open_top = op.get("open_top", True)
                require(isinstance(open_top, bool), "Expected boolean open_top")
                expr = f"shell({t},open_top={'true' if open_top else 'false'})"
            elif k == "inset":
                allowed.update(["side", "amount", "depth"])
                side = op.get("side")
                require(
                    side
                    in (
                        "top",
                        "bottom",
                        "left",
                        "right",
                        "front",
                        "back",
                        "sides",
                        "all",
                    ),
                    "Unknown inset side",
                )
                amt = num(op.get("amount"))
                require(amt > 0, "Expected positive inset amount")
                depth = num(op.get("depth", 0))
                expr = f"inset({side},{amt},depth={depth})"
            elif k == "bisect":
                allowed.update(["normal", "offset"])
                normal = vec(op.get("normal"))
                require(any(abs(c) > 1e-9 for c in normal), "Zero bisect normal")
                off = num(op.get("offset", 0))
                expr = f"bisect(normal={tuple(normal)},offset={off})"
            elif k == "remesh":
                allowed.add("voxel_size")
                vs = num(op.get("voxel_size", 0))
                require(0 <= vs <= 1, "Voxel size out of range 0..1")
                expr = f"remesh({vs})"
            elif k == "smooth":
                allowed.add("angle")
                ang = num(op.get("angle", 45))
                require(0 <= ang <= 180, "Smooth angle out of range 0..180")
                expr = f"smooth({ang})"
            elif k == "subsurf":
                allowed.add("levels")
                lvl = num(op.get("levels", 1))
                require(type(lvl) == int and 1 <= lvl <= 3, "Subsurf levels must be 1..3")
                expr = f"subsurf({lvl})"
            elif k == "deform":
                allowed.update(["kind", "axis", "angle", "factor", "path"])
                dkind = op.get("kind")
                require(
                    dkind in ("bend", "twist", "taper", "curve"),
                    f"Unknown deform kind: {dkind}",
                )
                axis = op.get("axis", "z")
                require(axis in ("x", "y", "z"), "Bad deform axis")
                if dkind == "taper":
                    factor = num(op.get("factor", 0.5))
                    require(factor > 0, "Expected positive taper factor")
                    expr = f"deform(taper,axis={axis},factor={factor})"
                elif dkind == "curve":
                    raw_path = op.get("path")
                    require(
                        isinstance(raw_path, list) and 2 <= len(raw_path) <= 32,
                        "Expected 2..32 points in curve deform",
                    )
                    pts = [tuple(vec(p, 3)) for p in raw_path]
                    expr = f"deform(curve,path={pts},axis={axis})"
                else:
                    ang = num(op.get("angle", 45))
                    expr = f"deform({dkind},axis={axis},angle={ang})"
            elif k == "mirror":
                allowed.add("axis")
                axis = op.get("axis")
                require(axis in ("x", "y", "z"), "Bad axis")
                expr = f"mirror({axis})"
                copies *= 2
            elif k == "array":
                allowed.update(["count", "step"])
                n = count(op.get("count"))
                copies *= n
                expr = f"array({n},{tuple(vec(op.get('step')))})"
            else:
                raise ValueError("Unknown operation")
            require(
                set(op) <= allowed and copies <= 128, "Unknown field or too many copies"
            )
            code += " | " + expr
        return code

    solved = {}
    stack = set()

    def visit(name):
        check_id(name)
        if name in solved:
            return solved[name]
        require(name in items and name not in stack, "Missing parent or cycle: " + name)
        stack.add(name)
        item = items[name]
        require(
            isinstance(item, dict)
            and set(item)
            <= {
                "shape",
                "ops",
                "at",
                "rotate",
                "parent",
                "color",
                "group",
                "genus",
                "avoid",
                "metallic",
                "material",
                "animate",
                "rig",
            },
            "Invalid solid " + name,
        )
        pos = vec(item.get("at", [0, 0, 0]))
        q = orientation(vec(item.get("rotate", [0, 0, 0])))
        parent = item.get("parent")
        if parent is not None:
            p = visit(parent)
            pos = [a + b for a, b in zip(p["center"], rotate(p["q"], pos))]
            q = mul(p["q"], q)
        group = item.get("group", "main")
        check_id(group)
        avoid = item.get("avoid", [])
        require(
            isinstance(avoid, list)
            and all(isinstance(n, str) and n in items and n != name for n in avoid),
            "Invalid avoid list",
        )
        genus = item.get("genus")
        require(genus is None or type(genus) == int and genus >= 0, "Invalid genus")
        mat_expr, fur_expr, color, metallic = emit_material(name, item, num)
        code = recipe(item)
        solved[name] = {
            "code": code,
            "center": pos,
            "q": q,
            "color": color,
            "metallic": metallic,
            "mat_expr": mat_expr,
            "fur_expr": fur_expr,
            "group": group,
            "shape": item["shape"][0],
            "on": [] if parent is None else [parent],
            "genus": genus,
            "avoid": avoid,
            "animated": bool(item.get("animate") or item.get("rig")),
        }
        stack.remove(name)
        return solved[name]

    for name in items:
        visit(name)
    validate_anim(doc, num, vec)
    validate_scene_cfg(doc.get("scene"), num, vec)
    h_meta = validate_hybrid(doc, num, vec)
    geo_ids = validate_geo_nodes(doc, num, vec)
    for name in geo_ids:
        spec = geo_nodes[name]
        mat_expr, fur_expr, color, metallic = emit_material(name, spec, num)
        solved[name] = {
            "code": f"geo_nodes({spec['output']})",
            "center": vec(spec.get("at", [0, 0, 0])),
            "q": orientation(vec(spec.get("rotate", [0, 0, 0]))),
            "color": color,
            "metallic": metallic,
            "mat_expr": mat_expr,
            "fur_expr": fur_expr,
            "group": spec.get("group", "main"),
            "shape": "geo_nodes",
            "on": [],
            "genus": None,
            "avoid": spec.get("avoid", []),
            "animated": h_meta["animated"],
            "imported": True,
        }
    for name in h_meta["imported"]:
        imp = imports[name]
        mat_expr, fur_expr, color, metallic = emit_material(name, imp, num)
        solved[name] = {
            "code": f"import({imp['file']})",
            "center": vec(imp.get("at", [0, 0, 0])),
            "q": orientation(vec(imp.get("rotate", [0, 0, 0]))),
            "color": color,
            "metallic": metallic,
            "mat_expr": mat_expr,
            "fur_expr": fur_expr,
            "group": imp.get("group", "main"),
            "shape": "import",
            "on": [],
            "genus": None,
            "avoid": imp.get("avoid", []),
            "animated": h_meta["animated"],
            "imported": True,
        }
    return solved


def compile_bob_scene(
    doc,
    clip_filter=None,
    include_scene=False,
    include_fur=False,
    camera_override=None,
    render_override=None,
):
    """Compile a solid scene doc with optional animation/rigs/scene/PBR into a Bob-Pipe script."""
    nodes = compile_doc(doc)
    num, vec = make_resolvers(doc.get("params", {}))

    return compile_scene_script(
        doc,
        nodes,
        num,
        vec,
        clip_filter=clip_filter,
        include_scene=include_scene,
        include_fur=include_fur,
        camera_override=camera_override,
        render_override=render_override,
    )


def _local_extents(item, params, geo=None):
    def resolve(v):
        if isinstance(v, str) and v.startswith("$"):
            return float(params[v[1:]])
        return float(v)

    if geo and "bounds" in geo and "origin" in geo and "q" in geo:
        lo, hi = geo["bounds"]
        origin = geo["origin"]
        q = geo["q"]
        inv_q = [q[0], -q[1], -q[2], -q[3]]
        corners = [
            rotate(inv_q, [x - origin[0], y - origin[1], z - origin[2]])
            for x in (lo[0], hi[0])
            for y in (lo[1], hi[1])
            for z in (lo[2], hi[2])
        ]
        axes = list(zip(*corners))
        return [min(a) for a in axes], [max(a) for a in axes]
    shape = item.get("shape", ["box", 0.2, 0.2, 0.2])
    kind = shape[0]
    if kind == "box":
        hx, hy, hz = (resolve(shape[i]) / 2 for i in (1, 2, 3))
        return [-hx, -hy, -hz], [hx, hy, hz]
    if kind == "cylinder":
        r, h = resolve(shape[1]), resolve(shape[2])
        return [-r, -r, -h / 2], [r, r, h / 2]
    if kind == "cone":
        r0, r1, h = resolve(shape[1]), resolve(shape[2]), resolve(shape[3])
        r = max(r0, r1)
        return [-r, -r, -h / 2], [r, r, h / 2]
    if kind == "sphere":
        r = resolve(shape[1])
        return [-r, -r, -r], [r, r, r]
    if kind == "torus":
        big, small = resolve(shape[1]), resolve(shape[2])
        return [-big - small, -big - small, -small], [big + small, big + small, small]
    if kind == "extrude":
        xs = [resolve(p[0]) for p in shape[1]]
        ys = [resolve(p[1]) for p in shape[1]]
        if isinstance(shape[2], list):
            z0, z1 = resolve(shape[2][0]), resolve(shape[2][1])
        else:
            z0, z1 = 0.0, resolve(shape[2])
        return [min(xs), min(ys), z0], [max(xs), max(ys), z1]
    if kind == "revolve":
        r = max(resolve(p[0]) for p in shape[1])
        zs = [resolve(p[1]) for p in shape[1]]
        return [-r, -r, min(zs)], [r, r, max(zs)]
    return [-0.1, -0.1, -0.1], [0.1, 0.1, 0.1]


def apply_region_op(doc, data, geometry=None):
    """Append a validated local region edit operation to a solid object."""
    require(
        isinstance(doc, dict) and doc.get("mode") == "solid",
        "Локальное редактирование участков доступно только в режиме solid",
    )
    require(isinstance(data, dict), "Expected region edit object")
    obj_id = data.get("id")
    require(
        isinstance(obj_id, str) and obj_id in doc.get("objects", {}),
        "Provide valid object id",
    )
    kind = data.get("kind")
    allowed_kinds = (
        "cut_hole",
        "cut_box",
        "add_boss",
        "add_box",
        "inset",
        "bevel",
        "bisect",
        "shell",
    )
    require(kind in allowed_kinds, f"Unknown region operation: {kind}")
    side = data.get("side", "top")
    require(side in SIDE_NORMALS, f"Invalid side: {side}")
    normal = SIDE_NORMALS[side]

    def pos_num(key, default=None):
        val = data.get(key, default)
        require(
            type(val) in (int, float) and 0 < val <= 100,
            f"Expected positive {key}",
        )
        return float(val)

    def any_num(key, default=0.0):
        val = data.get(key, default)
        require(
            type(val) in (int, float) and -100 <= val <= 100,
            f"Expected numeric {key}",
        )
        return float(val)

    updated = deepcopy(doc)
    item = updated["objects"][obj_id]
    ops = item.get("ops")
    if not isinstance(ops, list):
        ops = []
        item["ops"] = ops

    geo = (geometry or {}).get(obj_id)
    if "at" in data and data["at"] is not None:
        raw_at = data["at"]
        require(
            isinstance(raw_at, list)
            and len(raw_at) == 3
            and all(type(v) in (int, float) and -1000 <= v <= 1000 for v in raw_at),
            "Expected 3 numeric coordinates for at",
        )
        at = [float(v) for v in raw_at]
    else:
        lo, hi = _local_extents(item, updated.get("params", {}), geo)
        at = [(a + b) / 2 for a, b in zip(lo, hi)]
        for i, n in enumerate(normal):
            if n > 0:
                at[i] = hi[i]
            elif n < 0:
                at[i] = lo[i]

    eps = 0.002
    if kind in ("cut_hole", "add_boss"):
        radius = pos_num("radius", 0.015)
        depth = pos_num("depth", 0.025)
        sign = -1 if kind == "cut_hole" else 1
        shift = (depth - eps) / 2 * sign
        center = [round(a + n * shift, 6) for a, n in zip(at, normal)]
        op = {
            "op": "cut" if kind == "cut_hole" else "add",
            "shape": ["cylinder", round(radius, 6), round(depth + eps, 6)],
            "at": center,
        }
        rot = SIDE_ROT[side]
        if rot != [0, 0, 0]:
            op["rotate"] = rot
    elif kind in ("cut_box", "add_box"):
        w = pos_num("width", 0.04)
        h = pos_num("height", w)
        depth = pos_num("depth", 0.025)
        if side in ("top", "bottom"):
            dims = [round(w, 6), round(h, 6), round(depth + eps, 6)]
        elif side in ("front", "back"):
            dims = [round(w, 6), round(depth + eps, 6), round(h, 6)]
        else:
            dims = [round(depth + eps, 6), round(w, 6), round(h, 6)]
        sign = -1 if kind == "cut_box" else 1
        shift = (depth - eps) / 2 * sign
        center = [round(a + n * shift, 6) for a, n in zip(at, normal)]
        op = {
            "op": "cut" if kind == "cut_box" else "add",
            "shape": ["box", *dims],
            "at": center,
        }
    elif kind == "inset":
        amount = pos_num("amount", 0.015)
        depth = any_num("depth", -0.01)
        op = {
            "op": "inset",
            "side": side,
            "amount": round(amount, 6),
            "depth": round(depth, 6),
        }
    elif kind == "bevel":
        width = pos_num("width", 0.005)
        segments = data.get("segments", 3)
        require(type(segments) == int and 1 <= segments <= 16, "Expected segments 1..16")
        default_edges = {
            "top": "top_rim",
            "bottom": "bottom_rim",
            "front": "vertical",
            "back": "vertical",
            "left": "vertical",
            "right": "vertical",
        }[side]
        op = {
            "op": "bevel",
            "edges": data.get("edges") or default_edges,
            "width": round(width, 6),
            "segments": segments,
        }
    elif kind == "bisect":
        raw_n = data.get("normal") or list(normal)
        require(
            isinstance(raw_n, list)
            and len(raw_n) == 3
            and all(type(v) in (int, float) for v in raw_n),
            "Expected 3 numeric normal components",
        )
        mag = math.sqrt(sum(v * v for v in raw_n))
        require(mag > 1e-9, "Zero bisect normal")
        n_unit = [round(v / mag, 6) for v in raw_n]
        offset = (
            any_num("offset")
            if "offset" in data and data["offset"] is not None
            else round(sum(a * b for a, b in zip(at, n_unit)), 6)
        )
        op = {"op": "bisect", "normal": n_unit, "offset": offset}
    else:  # shell
        thickness = pos_num("thickness", 0.008)
        open_top = data.get("open_top", True)
        require(isinstance(open_top, bool), "Expected boolean open_top")
        op = {
            "op": "shell",
            "thickness": round(thickness, 6),
            "open_top": open_top,
        }

    ops.append(op)
    if kind in ("cut_hole", "cut_box", "add_boss", "add_box", "shell", "bisect"):
        item.pop("genus", None)
    compile_doc(updated)
    return updated
