"""Build the Pinewater valley diorama as an editable Agent3D project."""

import argparse
import itertools
import math
import random
from collections import defaultdict
from math import cos, hypot, sin, tau
from pathlib import Path

from agent3d.assembly import execute_scene
from agent3d.hybrid import store_mesh_asset

# Z up. Repeated scenery shares one faceted OBJ per pigment, so selecting a
# building in Studio doesn't require scrolling through thousands of grass blades.
COLORS = {
    "turf": "#a1be55",
    "grass": "#8eb448",
    "hill": "#78a442",
    "moss": "#588946",
    "sand": "#e7c182",
    "gravel": "#c89b68",
    "soil": "#8a5942",
    "earth": "#583d39",
    "rock": "#7f8792",
    "shale": "#596477",
    "granite": "#a2acb0",
    "snow": "#f2faff",
    "river": "#189fae",
    "deep": "#087d96",
    "shoal": "#54cbbb",
    "foam": "#b3f6e5",
    "spruce": "#164e45",
    "fir": "#25755a",
    "needle": "#39875b",
    "leaf": "#78aa36",
    "lime": "#bad446",
    "gold": "#ffb223",
    "amber": "#ed702e",
    "bark": "#5f3627",
    "wood": "#aa6030",
    "honey": "#d8954c",
    "linen": "#ffedc5",
    "red": "#bf4431",
    "ink": "#273747",
    "petal": "#ed5371",
    "lavender": "#9165be",
}
DURATION = 12
BRIDGE = -1.1
MILL = (-7.4, 1.9)
# centre, width, depth, eave height, heading, walls, roof
HOUSES = [
    (-9.8, -1.5, 2.38, 1.94, 1.42, 14, "#fff0c8", "#c94c2e"),
    (-5.85, -2.36, 2.32, 1.86, 1.23, -10, "#edac54", "#36576c"),
    (4.8, 1.45, 2.42, 2.06, 1.68, -12, "#ffdca4", "#b4382a"),
    (8.95, 2.42, 2.5, 2.12, 1.52, 10, "#ca6746", "#315067"),
    (8.2, -1.95, 2.65, 2.1, 1.42, 11, "#fff1c8", "#d95831"),
    (4.85, -4.75, 2.04, 1.76, 1.22, -16, "#7ab6ac", "#a43126"),
]


def clamp(t):
    return min(1, max(0, t))


def channel(y):
    """River centreline and wet half-width, widening into the millpond."""
    return (-0.35 + 1.4 * sin((y + 1) * 0.52), 1.08 + 0.15 * cos(y * 1.17) + 2.25 * clamp((-y - 2) / 4))


def bank(side, y):
    c, w = channel(y)
    return c + side * w


def height(x, y):
    c, w = channel(y)
    d = abs(x - c) - w
    wave = (
        0.19 * sin(0.58 * x + 0.3 * y)
        + 0.13 * sin(1.02 * y - 0.45 * x)
        + 0.07 * cos(1.62 * x + 0.72 * y)
    )
    mound = 1.02 * math.exp(-((x + 7.7) ** 2 + (y - 2.6) ** 2) / 14) + 0.73 * math.exp(
        -((x - 8) ** 2 + (y - 3.1) ** 2) / 18
    )
    return (
        0.035
        + 0.39 * clamp(d / 0.56)
        + clamp((d - 0.4) / 2.3) * (0.36 + mound + wave + 0.12 * max(0, y - 3))
    )


class Scenery:
    def __init__(self):
        self.rng = random.Random(137)
        self.meshes = defaultdict(list)
        self.objects = {}

    def face(self, color, *points):
        self.meshes[color].append(points)

    def stack(self, color, rings):
        self.face(color, *reversed(rings[0]))
        for a, b in itertools.pairwise(rings):
            for i in range(len(a)):
                self.face(color, a[i - 1], a[i], b[i], b[i - 1])
        self.face(color, *rings[-1])

    def trunk(self, color, x, y, z, r, top, h, n=8):
        self.stack(
            color,
            [
                [(x + size * cos(i * tau / n), y + size * sin(i * tau / n), level) for i in range(n)]
                for size, level in [(r, z), (top, z + h)]
            ],
        )

    def stone(self, color, x, y, z, r, h, depth=1, n=7):
        """Uneven rings form angular boulders and broadleaf tree crowns."""
        rand = self.rng.uniform
        a = rand(0, tau)
        angles = [a + tau * (i + rand(-0.16, 0.16)) / n for i in range(n)]
        rings = []
        for dz, size in [(-0.72, 0.56), (-0.12, 1), (0.54, 0.78), (0.88, 0.37)]:
            ring = []
            for theta in angles:
                k = r * size * rand(0.84, 1.14)
                ring.append(
                    (x + k * cos(theta), y + k * depth * sin(theta), z + h * (dz + rand(-0.08, 0.08)))
                )
            rings.append(ring)
        self.stack(color, rings)

    def beam(self, color, start, end, width, depth=None):
        """Rectangular timber with vertical sides along a sloped segment."""
        x, y, z = start
        dx, dy = end[0] - x, end[1] - y
        length = hypot(dx, dy)
        a, b = (dx / length, dy / length) if length else (1, 0)
        u = width / 2
        v = (depth or width) / 2
        if not length:
            self.stack(
                color,
                [
                    [(x + i * u, y + j * v, level) for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
                    for level in sorted((z, end[2]))
                ],
            )
        else:
            self.stack(
                color,
                [
                    [
                        (px - i * u * b, py + i * u * a, pz + j * v)
                        for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
                    ]
                    for px, py, pz in (start, end)
                ],
            )

    def solid(self, group, name, shape, at, color, rot=None, anim=None):
        key = group + "_" + name
        if key in self.objects:
            raise ValueError(key)
        obj = {
            "group": group,
            "shape": shape,
            "at": list(at),
            "color": COLORS.get(color, color),
            "metallic": 0,
            "material": {"roughness": 0.75},
        }
        if rot:
            obj["rotate"] = list(rot)
        if anim:
            obj["animate"] = anim
        self.objects[key] = obj

    def imports(self, root):
        items = {}
        for color, polys in self.meshes.items():
            lines = []
            for poly in polys:
                # Duplicate the rim across faces to keep crisp low-poly normals.
                lines.extend("v {:.5f} {:.5f} {:.5f}".format(*point) for point in poly)
                lines.append("f " + " ".join(map(str, range(-len(poly), 0))))
            asset = store_mesh_asset(root, color + ".obj", ("\n".join(lines) + "\n").encode())
            items["land_" + color] = {
                "file": asset["file"],
                "sha256": asset["sha256"],
                "color": COLORS[color],
                "group": "landscape",
                "metallic": 0,
                "material": {"roughness": 0.24 if color in ("river", "deep", "shoal") else 0.85},
            }
        return items

    def terrain(self):
        rand = self.rng.uniform
        ys = [i / 4 for i in range(-36, 37)]
        for side in (-1, 1):
            rows = []
            for y in ys:
                edge = bank(side, y)
                xs = [edge + side * d for d in (0, 0.21, 0.56)]
                xs.extend(xs[2] + (13 * side - xs[2]) * j / 22 for j in range(1, 23))
                row = []
                for i, x in enumerate(xs):
                    if i > 2 and i < len(xs) - 1 and abs(y) < 9:
                        x += rand(-0.1, 0.1)
                        yy = y + rand(-0.07, 0.07)
                    else:
                        yy = y
                    row.append((x, yy, height(x, yy)))
                rows.append(row if side == 1 else row[::-1])
            for a, b in itertools.pairwise(rows):
                for i in range(len(a) - 1):
                    j = i if side == 1 else len(a) - 2 - i
                    x, y, _ = a[i]
                    field = sin(x * 0.55 + y * 0.43) + cos(x * 0.45 - y * 0.62) + rand(-0.35, 0.35)
                    color = (
                        "moss"
                        if y > 4
                        else "hill"
                        if field < -0.55
                        else "grass"
                        if field < 0.72
                        else "turf"
                    )
                    if j < 2:
                        color = "sand" if j == 0 else "gravel"
                    self.face(color, a[i], a[i + 1], b[i])
                    self.face(color, b[i], a[i + 1], b[i + 1])
            # Exposed layers of soil along the edges of the cutaway.
            outer = [r[-1 if side == 1 else 0] for r in rows]
            for path in (rows[0], outer[::side], rows[-1][::-1]):
                for p, q in itertools.pairwise(path):

                    def floor(v):
                        return (*v[:2], -0.48 + 0.1 * sin(v[0] * 1.7 + v[1]))

                    self.face("soil", floor(p), floor(q), q, p)
                    self.face("earth", (*p[:2], -1), (*q[:2], -1), floor(q), floor(p))
        water = []
        for y in ys:
            c, w = channel(y)
            water.append([(c + t * w, y, 0) for t in (-1, -0.82, -0.48, 0.5, 0.84, 1)])
        for a, b in itertools.pairwise(water):
            for i, col in enumerate(("shoal", "river", "deep", "river", "shoal")):
                self.face(col, a[i], a[i + 1], b[i + 1], b[i])
            for i, j in ((-1, -1), (0, 1)):
                p, q = (a[i], b[i]) if j == 1 else (b[i], a[i])
                self.face("gravel", p, q, (*q[:2], 0.035), (*p[:2], 0.035))
        for row in (water[0], water[-1][::-1]):
            for a, b in itertools.pairwise(row):
                self.face("deep", (*a[:2], -1), (*b[:2], -1), b, a)
        for i in range(170):
            y = rand(-8.95, 8.94)
            c, w = channel(y)
            x = c + rand(-0.91, 0.91) * w
            r = rand(0.04, 0.28) * min(1, w * 0.52)
            self.face(
                "foam" if i % 4 == 0 else "shoal",
                (x - r, y, 0.012),
                (x, y - 0.025, 0.012),
                (x + r, y, 0.012),
                (x, y + 0.025, 0.012),
            )
        for i, (z, w, h, c) in enumerate(
            [(-1.07, 26.1, 0.2, "ink"), (-1.22, 26.22, 0.11, "honey"), (-1.42, 26.36, 0.3, "ink")]
        ):
            self.solid("base", str(i), ["box", w, w - 8, h], (0, 0, z), c)

    def mountain(self, x, y, r, h, lean):
        rand = self.rng.uniform
        n = 22
        angles = [tau * (i + rand(-0.26, 0.26)) / n for i in range(n)]
        folds = [rand(0.69, 1.12) for _ in angles]
        last = None
        for j, (radius, altitude) in enumerate(
            [(1, 0), (0.78, 0.32), (0.46, 0.61), (0.33, 0.72), (0.15, 0.89), (0.018, 1)]
        ):
            ring = []
            for a, f in zip(angles, folds):
                size = radius * r * f * rand(0.9, 1.12)
                z = altitude + rand(-0.1, 0.075) * (1 if j in (1, 2, 3) else 0.16)
                ring.append(
                    (
                        max(-12.97, min(12.97, x + size * cos(a) + lean * altitude)),
                        min(8.99, y + size * 0.87 * sin(a)),
                        (-0.2 if j == 0 else 0.63 + z * h),
                    )
                )
            if last:
                for i in range(n):
                    for tri in [(last[i - 1], last[i], ring[i]), (last[i - 1], ring[i], ring[i - 1])]:
                        snow = j >= 4 or (j == 3 and i % 3 == 0)
                        col = "snow" if snow else self.rng.choice(["rock", "shale", "rock", "granite"])
                        self.face(col, *tri)
            last = ring
        self.face("snow", *last)

    def pine(self, x, y, h):
        z = height(x, y) - 0.12
        self.trunk("bark", x, y, z, 0.052 * h, 0.027 * h, 0.68 * h, 6)
        k = self.rng.choice(
            [("spruce", "fir", "needle"), ("spruce", "spruce", "fir"), ("fir", "needle", "needle")]
        )
        a = self.rng.random() * tau
        for layer, col in enumerate(k):
            r = h * (0.25 - 0.041 * layer)
            base = z + h * (0.24 + 0.17 * layer)
            bottom = []
            for i in range(12):
                angle = a + i * tau / 12
                scale = r * (1 if i % 2 else 0.75)
                bottom.append(
                    (
                        x + scale * cos(angle),
                        y + scale * sin(angle),
                        base + (0.055 * h if i % 2 == 0 else 0),
                    )
                )
            self.face("spruce", *reversed(bottom))
            for i, p in enumerate(bottom):
                self.face(col, bottom[i - 1], p, (x + 0.022 * h * sin(a), y, base + 0.43 * h))

    def orchard(self, x, y, h):
        z = height(x, y) - 0.1
        self.trunk("bark", x, y, z, 0.062 * h, 0.035 * h, h * 0.72, 6)
        colors = self.rng.choice([("amber", "gold"), ("leaf", "lime"), ("needle", "leaf")])
        for i, (dx, dy, dz, s) in enumerate(
            [(-0.15, 0, 0.62, 0.24), (0.15, 0.025, 0.66, 0.23), (0, -0.045, 0.84, 0.27)]
        ):
            self.stone(colors[i // 2], x + dx * h, y + dy * h, z + dz * h, h * s, h * s * 1.04)

    def nature(self):
        for peak in [
            (-9.8, 7.1, 3.8, 5.5, 0.4),
            (-5.65, 7.4, 4.35, 7.65, 0.42),
            (-2.81, 7.6, 2.75, 4.32, 0.42),
            (3.7, 7.5, 4.25, 6.12, 0.9),
            (7.22, 7.22, 4.55, 7.65, -0.2),
            (10.8, 7.4, 2.8, 4.96, -0.24),
        ]:
            self.mountain(*peak)
        rand = self.rng.uniform
        trees = []
        for _ in range(1550):
            x, y = rand(-12.55, 12.55), rand(-8.55, 7.5)
            c, w = channel(y)
            if abs(x - c) - w < 0.55 or (y < 4 and abs(x) < 11.15 and not (y < -6.8 and abs(x) > 8.8)):
                continue
            if any(hypot(x - a, y - b) < 0.64 for a, b in trees):
                continue
            trees.append((x, y))
            self.pine(x, y, rand(0.88, 2.52) * (0.74 if y < -5 else 1))
        for x, y, h in [
            (-10.2, 2, 2.3),
            (-8.9, 3.32, 1.8),
            (-4.3, 1.1, 1.75),
            (-3.1, 2.25, 1.5),
            (-8, -3.3, 1.85),
            (-3.58, -3.44, 1.66),
            (3.1, -2.8, 1.85),
            (6.1, -3.9, 1.88),
            (10.4, -3.8, 2.25),
            (6.88, 2, 2.1),
            (10.25, 0.25, 1.75),
            (-7.3, -7.12, 1.55),
            (-5.5, 3.42, 2.1),
            (3.52, 3.52, 2.1),
            (10.2, 3.92, 1.6),
            (9, -5.7, 1.65),
        ]:
            self.orchard(x, y, h)
        for i in range(290):
            y = rand(-8.9, 8.9)
            x = bank(self.rng.choice([-1, 1]), y) + rand(-0.24, 0.24)
            r = rand(0.055, 0.25)
            self.stone(
                self.rng.choice(["granite", "rock", "shale"]),
                x,
                y,
                max(0.01, height(x, y) - 0.04),
                r,
                0.72 * r,
                0.8,
                5,
            )

    def house(self, num, house):
        x, y, w, d, h, angle, wall, roof = house
        a = math.radians(angle)
        group = f"cabin{num}"
        z = height(x, y) + 0.12

        def piece(name, shape, dx, dy, dz, color, rx=0, ry=0):
            pos = (x + dx * cos(a) - dy * sin(a), y + dx * sin(a) + dy * cos(a), z + dz)
            self.solid(group, name, shape, pos, color, (rx, ry, angle))

        def box(name, dx, dy, dz, sx, sy, sz, color, ry=0):
            piece(name, ["box", sx, sy, sz], dx, dy, dz, color, 0, ry)

        f = -d / 2
        rise = 0.39 * w
        box("stone", 0, 0, -0.43, w + 0.1, d + 0.1, 0.9, "rock")
        box("wall", 0, 0, h / 2, w, d, h, wall)
        piece("gable", ["extrude", [[-w / 2, 0], [w / 2, 0], [0, rise]], d], 0, d / 2, h, wall, 90)
        box("sill", 0, 0, 0.074, w + 0.055, d + 0.055, 0.125, "bark")
        box("tie", 0, 0, h - 0.05, w + 0.075, d + 0.08, 0.11, "bark")
        slope = math.degrees(math.atan2(rise, w / 2))
        for i, s in enumerate((-1, 1)):
            for j, t in enumerate((-1, 1)):
                box(
                    f"post{i}{j}", s * (w / 2 - 0.035), t * (d / 2 - 0.035), h / 2, 0.12, 0.12, h, "bark"
                )
            xx = s * (w / 4 + 0.085)
            top = h + rise / 2 - 0.01
            length = hypot(w / 2, rise) + 0.32
            box(f"roof{i}", xx, 0, top, length, d + 0.45, 0.143, roof, s * slope)
            box(f"fascia{i}", xx, f - 0.238, top - 0.036, length, 0.07, 0.155, "bark", s * slope)
            box(f"edge{i}", s * (w / 2 + 0.19), 0, h - 0.114, 0.09, d + 0.51, 0.115, "bark")
            for j in range(5):
                box(
                    f"rib{i}_{j}",
                    xx,
                    (j - 2) * (d + 0.24) / 4,
                    top + 0.08,
                    length,
                    0.032,
                    0.038,
                    roof,
                    s * slope,
                )
            # Window boxes, muntins and painted shutters.
            wx = s * w * 0.312
            box(f"reveal{i}", wx, f - 0.03, 0.68, 0.49, 0.09, 0.59, "bark")
            box(f"glass{i}", wx, f - 0.088, 0.68, 0.39, 0.04, 0.47, "ink")
            box(f"mullion{i}", wx, f - 0.12, 0.68, 0.038, 0.045, 0.48, "linen")
            box(f"cross{i}", wx, f - 0.12, 0.71, 0.39, 0.045, 0.036, "linen")
            for j, t in enumerate((-1, 1)):
                box(
                    f"shutter{i}_{j}",
                    wx + t * 0.318,
                    f - 0.07,
                    0.69,
                    0.122,
                    0.061,
                    0.55,
                    "#276963" if num % 2 == 0 else "red",
                )
            box(f"box{i}", wx, f - 0.14, 0.355, 0.54, 0.19, 0.13, "wood")
            for j in range(4):
                piece(
                    f"bloom{i}_{j}",
                    ["sphere", 0.062],
                    wx + 0.121 * (j - 1.5),
                    f - 0.174,
                    0.46,
                    ("red", "gold", "petal", "red")[j],
                )
            for j in range(2):
                yy = (j - 0.5) * d * 0.43
                box(f"side{i}_{j}", s * (w / 2 + 0.02), yy, 0.66, 0.065, 0.45, 0.57, "ink")
                box(f"sideframe{i}_{j}", s * (w / 2 + 0.065), yy, 0.66, 0.04, 0.04, 0.57, "linen")
                box(f"sidesill{i}_{j}", s * (w / 2 + 0.061), yy, 0.365, 0.13, 0.55, 0.062, "wood")
        box("ridge", 0, 0, h + rise + 0.052, 0.146, d + 0.53, 0.135, roof)
        box("loft", 0, f - 0.04, h + rise * 0.35, 0.31, 0.095, 0.34, "bark")
        box("loft_glass", 0, f - 0.1, h + rise * 0.35, 0.205, 0.05, 0.22, "gold")
        box("frame", 0, f - 0.075, 0.505, 0.57, 0.13, 1.01, "bark")
        box("door", 0, f - 0.153, 0.455, 0.44, 0.058, 0.88, "wood")
        box("knob", 0.142, f - 0.2, 0.44, 0.051, 0.056, 0.06, "gold")
        for j in range(3):
            box(
                f"step{j}",
                0,
                f - 0.23 - 0.18 * j,
                -0.45 - 0.09 * j,
                0.75 + 0.05 * j,
                0.25,
                0.91,
                "granite",
            )
        box("chimney", -0.29 * w, 0.22 * d, h + 0.55, 0.27, 0.325, 1.1, "red")
        box("cap", -0.29 * w, 0.22 * d, h + 1.1, 0.36, 0.41, 0.13, "shale")

    def windmill(self):
        x, y = MILL
        z = height(x, y)

        def part(name, shape, dz, col, dy=0, rot=None):
            self.solid("mill", name, shape, (x, y + dy, z + dz), col, rot)

        part("foot", ["cylinder", 1.01, 0.92], -0.19, "rock")
        part("tower", ["cone", 0.954, 0.62, 3.54], 1.84, "linen")
        for j, (level, r) in enumerate([(0.24, 0.98), (1.54, 0.9), (3.36, 0.74), (3.54, 0.79)]):
            part(f"band{j}", ["cylinder", r, 0.11], level, "bark")
        part("roof", ["cone", 0.93, 0.085, 0.99], 4.08, "red")
        part("spire", ["sphere", 0.128], 4.62, "gold")
        part("door", ["box", 0.47, 0.15, 0.86], 0.57, "bark", -0.91)
        part("loft", ["box", 0.29, 0.17, 0.42], 2.08, "ink", -0.78)
        part("shaft", ["cylinder", 0.155, 0.85], 3.18, "bark", -0.85, (90, 0, 0))
        part("hub", ["cylinder", 0.223, 0.3], 3.18, "red", -1.27, (90, 0, 0))
        part("pin", ["sphere", 0.103], 3.18, "gold", -1.44)
        pivot = [x, y - 1.17, z + 3.18]
        for i in range(4):
            anim = {
                "move": {"keys": [[0, pivot], [DURATION, pivot]]},
                "rotate": {
                    "keys": [[t, [0, i * 90 + 27 + t * 30, 0]] for t in range(DURATION + 1)],
                    "ease": "linear",
                },
            }

            def sail(name, at, size, color, i=i, anim=anim):
                self.solid("rotor", f"sail{i}_{name}", ["box", *size], at, color, anim=anim)

            sail("spar", (0, 0, 1.17), (0.086, 0.092, 2.38), "bark")
            sail("cloth", (0.215, 0.014, 1.55), (0.39, 0.042, 1.53), "linen")
            sail("border", (0.414, 0, 1.55), (0.033, 0.06, 1.58), "wood")
            for j in range(6):
                sail(f"rib{j}", (0.222, -0.035, 0.79 + 0.304 * j), (0.465, 0.04, 0.038), "wood")

    def bridge(self):
        c = channel(BRIDGE)[0]

        def deck(x):
            return 1.03 - 0.098 * x * x

        for i in range(-10, 11):
            x = i * 0.194
            self.solid(
                "bridge",
                f"deck{i + 10}",
                ["box", 0.187, 1.18, 0.108],
                (c + x, BRIDGE, deck(x)),
                "wood" if i % 3 == 0 else "honey",
                (0, math.degrees(math.atan(0.196 * x)), 0),
            )
        for s in (-1, 1):
            y = BRIDGE + s * 0.52
            for i in range(-3, 4):
                x = i * 0.63
                self.beam(
                    "bark",
                    (c + x, y, deck(x) - (0.86 if abs(i) == 2 else 0.21)),
                    (c + x, y, deck(x) + 0.53),
                    0.09,
                )
                self.trunk("honey", c + x, y, deck(x) + 0.52, 0.083, 0.061, 0.065, 6)
                if i < 3:
                    for dz, w in [(0.42, 0.068), (0.21, 0.043), (-0.115, 0.15)]:
                        self.beam(
                            "bark", (c + x, y, deck(x) + dz), (c + x + 0.63, y, deck(x + 0.63) + dz), w
                        )
        for i in range(12):
            self.beam(
                "wood" if i % 3 == 0 else "honey",
                (2.25 + i * 0.16, -6.18, 0.27),
                (2.25 + i * 0.16, -7.12, 0.27),
                0.15,
                0.095,
            )
        for x in [2.26, 3.7]:
            for y in [-7.08, -6.21]:
                self.trunk("bark", x, y, -0.04, 0.081, 0.072, 0.53)
                self.trunk("honey", x, y, 0.46, 0.085, 0.085, 0.075)

    def road(self, points, width=0.56):
        """Drape the path and its broken edges over the same bank profile."""
        last = None
        for (x, y), (xx, yy) in itertools.pairwise(points):
            a = math.atan2(yy - y, xx - x)
            steps = math.ceil(hypot(xx - x, yy - y) * 6)
            for i in range(steps + 1):
                u = x + (xx - x) * i / steps
                v = y + (yy - y) * i / steps
                row = []
                for s in (-1, 0, 1):
                    r = s * width * self.rng.uniform(0.44, 0.55)
                    px, py = u - r * sin(a), v + r * cos(a)
                    row.append((px, py, height(px, py) + 0.046))
                if last:
                    for j in range(2):
                        self.face("sand", last[j], row[j], row[j + 1], last[j + 1])
                last = row

    def fence(self, start, end, count):
        x, y = start
        px, py, pz = x, y, height(x, y)
        for i in range(count + 1):
            a = x + i * (end[0] - x) / count
            b = y + i * (end[1] - y) / count
            z = height(a, b)
            self.beam("wood", (a, b, z - 0.08), (a, b, z + 0.37), 0.066)
            if i:
                for dz in (0.14, 0.29):
                    self.beam("honey", (px, py, pz + dz), (a, b, z + dz), 0.041, 0.055)
            px, py, pz = a, b, z

    def meadow(self):
        self.road(
            [(-2.28, BRIDGE), (-3.17, -0.55), (-4.72, -0.55), (-6.55, -0.28), (-7.3, 0.28), (-7.4, 1)],
            0.65,
        )
        self.road([(-6.55, -0.28), (-7.56, -1.7), (-8.1, -3.08), (-9.45, -2.87)])
        self.road([(-8.1, -3.08), (-7.62, -4.05), (-6.23, -4.09), (-5.96, -3.5)])
        self.road([(1.47, BRIDGE), (2.42, -0.9), (3.78, -0.46), (4.55, 0.17)])
        self.road([(3.78, -0.46), (6.36, -0.18), (8.05, 0.26), (9.1, 1.2)])
        self.road([(6.36, -0.18), (6.08, -2.67), (7, -3.6), (8.4, -3.32)])
        self.road([(6.08, -2.67), (5.05, -2.94), (3.03, -4.55), (3.4, -5.95), (4.5, -5.91)])
        for p, q, n in [
            ((-10.8, -4.2), (-8.6, -4.2), 5),
            ((-8.6, -4.2), (-8.6, -6.95), 6),
            ((-8.6, -6.95), (-11.1, -6.95), 5),
            ((-6.88, -4.75), (-5.5, -4.75), 3),
            ((-6.88, -4.75), (-6.88, -6.38), 4),
            ((6.65, -4.65), (10.7, -4.65), 8),
            ((10.7, -4.65), (10.7, -6.66), 4),
            ((6.65, -6.75), (8.45, -6.75), 4),
            ((3.25, 0.25), (2.96, 2.48), 5),
            ((-5.52, 0.45), (-3.5, 0.4), 4),
        ]:
            self.fence(p, q, n)
        rand = self.rng.uniform
        # Rows of barley, with alternating patches of ripening ears.
        for i in range(12):
            x = -10.89 + 0.19 * i
            for j in range(22):
                y = -6.66 + j * 0.109
                z = height(x, y)
                h = rand(0.16, 0.33)
                self.trunk("honey" if i % 3 == 0 else "gold", x, y, z - 0.045, 0.068, 0.045, h, 5)
                self.trunk("gold" if j % 4 else "linen", x, y, z + h - 0.06, 0.064, 0.012, 0.123, 5)
        for i in range(5):
            x = 7.15 + 0.66 * i
            y = rand(-6.4, -5.18)
            z = height(x, y)
            self.stone("linen", x, y, z + 0.245, 0.223, 0.207, 0.78, 6)
            self.stone("ink", x + 0.188, y - 0.085, z + 0.283, 0.115, 0.118, 0.89, 5)
            for s in (-1, 1):
                for t in (-1, 1):
                    self.trunk("bark", x + s * 0.1, y + t * 0.064, z - 0.04, 0.029, 0.028, 0.245, 4)
        for i in range(1150):
            x, y = rand(-12.72, 12.72), rand(-8.9, 4.7)
            c, w = channel(y)
            if abs(x - c) - w < 0.65 or any(
                abs(x - a) < 1.53 and abs(y - b) < 1.54 for a, b, *_ in HOUSES
            ):
                continue
            z = height(x, y)
            col = self.rng.choice(["leaf", "moss", "lime"])
            for j in range(3):
                dx = rand(-0.07, 0.07)
                self.face(
                    col,
                    (x + dx - 0.023, y, z - 0.025),
                    (x + dx + 0.022, y, z - 0.025),
                    (x + dx * 2, y + 0.04, z + rand(0.062, 0.16)),
                )
            if i % 4 == 0:
                color = self.rng.choice(["linen", "gold", "petal", "lavender"])
                self.trunk(color, x, y, z + 0.06, 0.048, 0.033, 0.055, 5)

    def shoreline(self):
        rand = self.rng.uniform
        for x, y, h in [
            (-6.2, -7.3, 1.68),
            (-5.72, -7.98, 1.29),
            (-5.25, -7.31, 1.72),
            (-4.83, -7.92, 0.98),
            (6.56, -7.72, 1.46),
            (7.11, -8.13, 1.84),
            (5.75, -7.97, 1.13),
            (-3.1, 3.54, 2.02),
            (-2.57, 2.84, 1.54),
            (-2.32, 3.65, 2.26),
            (-1.83, 2.43, 1.23),
            (2.7, 3.48, 1.36),
        ]:
            self.pine(x, y, h)
        # Reeds and pads collect on the sheltered margins of the pond.
        for side, y in [(-1, -8.28), (-1, -5.51), (-1, -3.84), (1, -7.97), (1, -5.04), (1, 1.77)]:
            for i in range(17):
                yy = y + rand(-0.31, 0.31)
                x = bank(side, yy) - side * rand(0.12, 0.33)
                h = rand(0.14, 0.46)
                self.trunk("moss", x, yy, 0, 0.022, 0.008, h, 4)
                if i % 4 == 0:
                    self.trunk("wood", x, yy, h * 0.8, 0.028, 0.024, 0.094, 5)
            for i in range(7):
                yy = y + rand(-0.49, 0.49)
                x = bank(side, yy) - side * rand(0.33, 0.86)
                r = rand(0.06, 0.143)
                self.trunk("leaf", x, yy, 0.013, r, r, 0.016, 7)
                if i % 3 == 0:
                    self.trunk("petal", x, yy, 0.028, r * 0.32, r * 0.46, 0.054, 6)
        for i in range(4):
            x = -1.38 - 0.36 * i
            y = -4.06 - 0.18 * i - 0.18 * sin(2 * i)
            r = 0.125 if i == 0 else 0.092
            self.stone("linen" if i == 0 else "gold", x, y, 0.046, r, 0.68 * r, 0.68, 6)
            self.stone("spruce" if i == 0 else "gold", x + r * 0.7, y, 0.11, r * 0.58, r * 0.58, 1, 6)
            self.beam("amber", (x + r, y, 0.1), (x + 1.6 * r, y, 0.1), 0.072, 0.043)
        for sign in (-1, 1):
            x = channel(BRIDGE)[0] + sign * 1.89
            y = BRIDGE + 0.52
            self.trunk("bark", x, y, 1.05, 0.05, 0.043, 0.6)
            self.trunk("ink", x, y, 1.61, 0.135, 0.135, 0.055, 4)
            self.trunk("gold", x, y, 1.66, 0.102, 0.102, 0.21, 4)
            self.trunk("ink", x, y, 1.87, 0.156, 0.016, 0.121, 4)

    def lake(self):
        def track(fn):
            return {"ease": "linear", "keys": [[i / 4, list(fn(i * tau / 48))] for i in range(49)]}

        boat = {
            "move": track(
                lambda a: (0.36 + 0.44 * cos(a), -6.49 + 0.21 * sin(a), 0.105 + 0.029 * sin(4 * a))
            ),
            "rotate": track(lambda a: (3 * cos(4 * a), 2 * sin(4 * a), -12 + 9 * cos(a))),
        }

        def part(name, shape, pos, color, rot=None):
            self.solid("boat", name, shape, pos, color, rot, boat)

        hull = [[-0.94, 0], [-0.52, -0.31], [0.6, -0.31], [0.96, 0], [0.6, 0.31], [-0.52, 0.31]]
        part("hull", ["extrude", hull, 0.25], (0, 0, -0.17), "red")
        part("deck", ["extrude", hull, 0.05], (0, 0, 0.08), "honey")
        part("mast", ["cylinder", 0.03, 1.78], (0.095, 0, 0.94), "bark")
        part(
            "main",
            ["extrude", [[-0.78, 0], [0, 0], [0, 1.39]], 0.03],
            (0.05, 0, 0.31),
            "linen",
            (90, 0, 0),
        )
        part(
            "jib", ["extrude", [[0, 0], [0.66, 0], [0, 1.12]], 0.03], (0.16, 0, 0.34), "gold", (90, 0, 0)
        )
        part(
            "flag",
            ["extrude", [[-0.38, 0.094], [0, 0], [0, 0.18]], 0.032],
            (0.1, 0, 1.65),
            "red",
            (90, 0, 0),
        )
        for i in range(5):

            def flight(a, i=i):
                t = a + i * 0.18
                return (5.5 * cos(t), 1 + 2.6 * sin(t) + i * 0.28, 5.75 + 0.27 * i + 0.35 * cos(2 * t))

            anim = {
                "move": track(flight),
                "rotate": track(lambda a, i=i: (0, 10 * cos(6 * a), 360 * a / tau + 90 + i * 10)),
            }
            for j, s in enumerate((-1, 1)):
                wing = {
                    "move": anim["move"],
                    "rotate": track(
                        lambda a, i=i, s=s: (
                            s * (16 + 24 * sin(9 * a + i)),
                            0,
                            360 * a / tau + 90 + i * 10,
                        )
                    ),
                }
                part_id = f"bird{i}_{j}"
                self.solid(
                    "birds", part_id, ["box", 0.082, 0.342, 0.034], (0, s * 0.164, 0), "linen", anim=wing
                )
            self.solid("birds", f"body{i}", ["box", 0.27, 0.087, 0.07], (0, 0, 0), "ink", anim=anim)


def build(root):
    scene = Scenery()
    scene.terrain()
    scene.nature()
    for num, house in enumerate(HOUSES):
        scene.house(num, house)
    scene.windmill()
    scene.bridge()
    scene.meadow()
    scene.shoreline()
    scene.lake()
    return {
        "mode": "solid",
        "params": {},
        "objects": scene.objects,
        "imports": scene.imports(root),
        "animation": {
            "fps": 24,
            "frames": DURATION * 24,
            "clips": [{"name": "valley", "duration": DURATION}],
        },
        "scene": {
            "camera": {"at": [8, -40, 24], "look": [0, 0, 1.58], "fov": 30},
            "world": {"top": "#86bcde", "horizon": "#ffedcd", "bottom": "#8299ba", "strength": 0.76},
            "lights": [
                {
                    "kind": "area",
                    "at": [-11, -9, 18],
                    "look": [0, 0, 0],
                    "size": 5,
                    "power": 4400,
                    "color": "#fff0d6",
                },
                {
                    "kind": "area",
                    "at": [9, 4, 14],
                    "look": [0, 0, 2],
                    "size": 8,
                    "power": 2100,
                    "color": "#cfeaff",
                },
            ],
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    target = parser.parse_args().project
    result = execute_scene(target, "apply", build(target), expected=0)
    print(result["file"], len(result["geometry"]), "parts")
