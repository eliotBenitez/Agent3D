"""Parametric upright solids. Lengths in metres; offsets relative to parent centroid."""

import math
import re
from itertools import combinations

from agent3d.desk import EPS, require


def check_id(name):
    require(
        isinstance(name, str) and re.fullmatch("[a-z][a-z0-9_]{0,35}", name),
        f"Invalid id: {name}",
    )


def number(x):
    require(
        type(x) in (float, int) and -100 <= x <= 100,
        "Expected finite number within ±100 m",
    )
    return x


def separation(a, b):
    return [
        max(x - w, y - z) for x, y, z, w in zip(a[0], b[0], a[1], b[1], strict=True)
    ]


def constraints(nodes):
    checks = {}
    for name, obj in nodes.items():
        a = obj["bounds"]
        for parent in obj["on"] or ["floor"]:
            gap = a[0][2]
            if parent != "floor":
                b = nodes[parent]["bounds"]
                gap -= b[1][2]
                # Conservative, inscribed square guarantees a positive area of contact.
                for k in (0, 1):

                    def span(o, k=k):
                        mid = o["center"][k]
                        radius = o["size"][k] / (
                            math.sqrt(8) if o["shape"] == "cylinder" else 2
                        )
                        return mid - radius, mid + radius

                    x, y = span(obj)
                    u, v = span(nodes[parent])
                    require(
                        min(y, v) - max(x, u) > EPS,
                        f"{name} lacks confirmed support on {parent}",
                    )
            require(abs(gap) <= EPS, f"{name} / {parent}: gap {gap}")
            checks[name + "/" + parent] = gap
    for a, b in combinations(nodes, 2):
        require(
            max(separation(nodes[a]["bounds"], nodes[b]["bounds"])) >= -EPS,
            f"Overlapping bounds: {a}, {b}",
        )
    return checks


def solve(doc):
    require(
        isinstance(doc, dict) and set(doc) <= {"params", "objects", "semantics"},
        "Expected params and objects",
    )
    params = doc.get("params", {})
    items = doc.get("objects")
    require(
        isinstance(params, dict) and isinstance(items, dict) and 1 <= len(items) <= 128,
        "Expected 1..128 objects",
    )
    for key, val in params.items():
        check_id(key)
        number(val)

    def resolve(x):
        if isinstance(x, str) and x.startswith("$"):
            require(x[1:] in params, "Missing parameter " + x)
            return params[x[1:]]
        return number(x)

    nodes = {}
    stack = set()

    def visit(name):
        check_id(name)
        require(name in items and name != "floor", "Missing or reserved id " + name)
        if name in nodes:
            return nodes[name]
        require(name not in stack, "Dependency cycle: " + name)
        stack.add(name)
        item = items[name]
        require(
            isinstance(item, dict)
            and set(item) <= {"shape", "size", "on", "xy", "color", "group"},
            "Invalid node " + name,
        )
        shape = item.get("shape", "box")
        require(shape in ("box", "cylinder"), "Unknown primitive")
        dims = item.get("size")
        xy = item.get("xy", [0, 0])
        require(
            isinstance(dims, list)
            and len(dims) == 3
            and isinstance(xy, list)
            and len(xy) == 2,
            "Bad dimensions or xy",
        )
        size = list(map(resolve, dims))
        require(
            min(size) >= 0.001 and (shape == "box" or size[0] == size[1]),
            "Positive sizes ≥1mm, cylinder X=Y",
        )
        parents = item.get("on", [])
        require(
            isinstance(parents, list)
            and all(isinstance(p, str) for p in parents)
            and len(set(parents)) == len(parents),
            "Invalid supports",
        )
        supports = [visit(p) for p in parents]
        center = [
            resolve(x)
            + (sum(p["center"][k] for p in supports) / len(supports) if supports else 0)
            for k, x in enumerate(xy)
        ]
        center.append((supports[0]["bounds"][1][2] if supports else 0) + size[2] / 2)
        bounds = [[x + s * d / 2 for x, d in zip(center, size)] for s in (-1, 1)]
        require(all(abs(x) <= 100 for row in bounds for x in row), "Outside workspace")
        group = item.get("group", "main")
        check_id(group)
        color = item.get("color", "#c78c53")
        require(
            isinstance(color, str) and re.fullmatch("#[0-9a-fA-F]{6}", color),
            "Expected #RRGGBB",
        )
        nodes[name] = {
            "shape": shape,
            "size": size,
            "center": center,
            "bounds": bounds,
            "on": parents,
            "group": group,
            "color": color,
        }
        stack.remove(name)
        return nodes[name]

    for name in items:
        visit(name)
    constraints(nodes)
    return nodes


def query(nodes, filters):
    require(
        isinstance(filters, dict)
        and set(filters) <= {"group", "shape", "on", "near", "radius", "id"},
        "Invalid query",
    )
    near = filters.get("near")
    require(
        "near" not in filters or isinstance(near, str) and near in nodes,
        "Unknown near id",
    )
    require(
        "radius" not in filters or near and number(filters["radius"]) >= 0,
        "Radius needs near",
    )
    result = {}
    for name, o in nodes.items():
        if any(
            filters[k] != v
            for k, v in [("id", name), ("shape", o["shape"]), ("group", o["group"])]
            if k in filters
        ):
            continue
        if "on" in filters and filters["on"] not in (o["on"] or ["floor"]):
            continue
        if near:
            if name == near:
                continue
            dist = math.hypot(
                *(max(x, 0) for x in separation(o["bounds"], nodes[near]["bounds"]))
            )
            if dist > filters.get("radius", math.inf) + EPS:
                continue
            o = dict(o, aabb_distance_m=dist)
        result[name] = o
    return result
