# Dimensions and centres in metres, Z up.
def parts(h):
    items = {"top": ([1.6, 0.8, 0.04], [0, 0, h - 0.02], "oak")}
    for i, (x, y) in enumerate((x, y) for x in (-0.72, 0.72) for y in (-0.32, 0.32)):
        items[f"leg{i}"] = ([0.06, 0.06, h - 0.04], [x, y, (h - 0.04) / 2], "oak")
    items.update(
        base=([0.26, 0.19, 0.014], [0, 0.12, h + 0.007], "graphite"),
        neck=([0.052, 0.04, 0.18], [0, 0.14, h + 0.104], "graphite"),
        frame=([0.62, 0.052, 0.36], [0, 0.14, h + 0.374], "graphite"),
        display=([0.596, 0.004, 0.334], [0, 0.112, h + 0.374], "teal"),
    )
    return items


def recipe():
    colors = {"oak": "#c78342", "graphite": "#282e39", "teal": "#168e98"}
    return "".join(
        f'{name} = box({",".join(map(str, d))}) | move({",".join(map(str, p))}) | mat("{m}", color="{colors[m]}")\n'
        for name, (d, p, m) in parts(0.75).items()
    )


# Physical support, not Blender parenting (leg scales must not propagate).
SUPPORT = {
    **{f"leg{i}": ["floor"] for i in range(4)},
    "top": [f"leg{i}" for i in range(4)],
    "base": ["top"],
    "neck": ["base"],
    "frame": ["neck"],
    "display": ["frame"],
}


def transforms(height):
    target = parts(height)
    original = parts(0.75)
    result = {}
    for name, parents in SUPPORT.items():
        if parents == ["floor"]:
            result[name] = (target[name][0][2] / original[name][0][2], 0.0)
        elif name == "top":
            result[name] = (1.0, height - 0.75)
        else:
            result[name] = (1.0, result[parents[0]][1])
    return result
