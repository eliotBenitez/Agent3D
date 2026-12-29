"""Non-destructive recipes. Keep optional geometry dependencies out of the catalog."""

from copy import deepcopy

MODIFIERS = (
    "subdivision",
    "bevel",
    "boolean",
    "mirror",
    "array",
    "shrinkwrap",
    "surface_deform",
    "lattice",
    "weighted_normal",
    "displace",
    "decimate",
    "voxel_remesh",
    "retopology",
    "smooth",
    "solidify",
    "bend",
    "twist",
)
SHADERS = (
    "principled",
    "mix_shader",
    "value",
    "color",
    "position",
    "generated",
    "uv",
    "normal",
    "object_info",
    "mapping",
    "math",
    "mix",
    "noise",
    "voronoi",
    "wave",
    "gradient",
    "checker",
    "color_ramp",
    "curve",
    "ao",
    "curvature",
    "image",
    "triplanar",
    "bump",
    "displacement",
    "fresnel",
    "layer_weight",
    "volume_absorption",
)


def advanced_objects(doc):
    from .materials import MATERIAL_PRESETS

    for name, item in doc.get("objects", {}).items():
        mat = item.get("material") or {}
        preset = MATERIAL_PRESETS.get(mat.get("preset"), {})
        if any(
            mat.get(k, preset.get(k))
            for k in ("iridescence", "sheen", "aniso", "subsurface", "dispersion", "clearcoat")
        ):
            yield name


def edit_recipe(doc, action, data):
    doc = deepcopy(doc)
    name = data["id"]
    key = "modifiers" if action == "modifier" else "shader_nodes"
    table = doc.setdefault(key, {})
    if action == "shader_nodes":
        if data["graph"] is None:
            table.pop(name, None)
        else:
            table[name] = deepcopy(data["graph"])
    else:
        stack = table.setdefault(name, [])
        uid = data["key"]
        i = next((i for i, m in enumerate(stack) if m["key"] == uid), len(stack))
        old = stack.pop(i) if i < len(stack) else {}
        if data.get("remove"):
            if not old:
                raise ValueError("Unknown modifier")
        else:
            index = data.get("index", i)
            if type(index) != int or not 0 <= index <= len(stack):
                raise ValueError("Invalid modifier index")
            stack.insert(
                index,
                {
                    **old,
                    **{k: v for k, v in data.items() if k not in ("id", "remove", "index")},
                    "key": uid,
                },
            )
        if not stack:
            del table[name]
    if not table:
        del doc[key]
    return doc


def affected(doc, previous, changed):
    """Expand dirty objects to include stacked operations and downstream targets."""
    dirty = set(changed)
    for key in ("modifiers", "shader_nodes"):
        before, after = previous.get(key, {}), doc.get(key, {})
        dirty.update(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        if previous.get("params") != doc.get("params"):
            dirty.update(after)
    for name in order(
        doc,
        set(doc.get("objects", {})) | set(doc.get("imports", {})) | set(doc.get("geo_nodes", {})),
    ):
        for op in doc.get("modifiers", {}).get(name, []):
            if op.get("target") in dirty and op.get("enabled", True):
                dirty.add(name)
    return sorted(dirty)


def order(doc, ids):
    stacks = doc.get("modifiers", {})
    graphs = doc.get("shader_nodes", {})
    if (
        not isinstance(stacks, dict)
        or not isinstance(graphs, dict)
        or (stacks.keys() | graphs.keys()) - set(ids)
    ):
        raise ValueError("Invalid recipe target")
    result = []
    pending = set()

    def visit(name):
        if name in result:
            return
        if name in pending:
            raise ValueError("Cyclic modifier dependency")
        pending.add(name)
        stack = stacks.get(name, [])
        keys = set()
        if not isinstance(stack, list) or len(stack) > 64:
            raise ValueError("Expected up to 64 modifiers")
        for m in stack:
            if (
                not isinstance(m, dict)
                or m.get("type") not in MODIFIERS
                or type(m.get("enabled", True)) != bool
            ):
                raise ValueError("Invalid modifier")
            k = m.get("key")
            if not isinstance(k, str) or not k or k in keys:
                raise ValueError("Expected unique modifier key")
            keys.add(k)
            if m["type"] in ("boolean", "surface_deform", "shrinkwrap"):
                if m.get("target") not in ids:
                    raise ValueError("Unknown modifier dependency")
                visit(m["target"])
        pending.remove(name)
        result.append(name)

    for name in sorted(stacks.keys() | graphs.keys()):
        visit(name)
    return result


def evaluate(doc, objs, skinned):
    from .modifiers import apply_stack
    from .shaders import bake
    from .solid import make_resolvers

    num, _ = make_resolvers(doc.get("params", {}))

    def resolve(x):
        if isinstance(x, list):
            return [resolve(v) for v in x]
        if isinstance(x, dict):
            return {k: resolve(v) for k, v in x.items()}
        return num(x) if isinstance(x, str) and x.startswith("$") else x

    for name in order(doc, objs):
        mo = objs[name]
        if name in skinned:
            raise ValueError("Apply recipes before rigging")
        try:
            if name in doc.get("modifiers", {}):
                stack = resolve(doc["modifiers"][name])
                apply_stack(mo, stack, objs)
                for op in stack:
                    if (
                        op.get("enabled", True)
                        and op["type"] == "boolean"
                        and op.get("hide_target", False)
                    ):
                        objs[op["target"]].extras["a3d_hidden"] = True
            if name in doc.get("shader_nodes", {}):
                bake(mo, resolve(doc["shader_nodes"][name]))
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            ArithmeticError,
        ) as error:
            raise ValueError(f"{name} recipe: {error}") from error
        mo.update_open()
