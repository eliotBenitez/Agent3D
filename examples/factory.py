"""Generate the editable Agent3D robot factory. Run with a destination directory."""

import argparse
import math
from pathlib import Path

from agent3d.assembly import execute_scene

# Coordinates in metres, Z up. Both the line and the shuttle deck are at 0.72.
BELT = -0.35
DOCK = -1.78
FEED = -4.25
PICK = -1.95
TEST = 2.12
INDEX = [(0, FEED), (1, FEED), (3, PICK), (5.5, PICK), (7, 0), (9, 0), (11, TEST)]
DARK = "#192636"
INK = "#091425"
SLATE = "#41576a"
STEEL = "#a9bfce"
WHITE = "#f4f3df"
ORANGE = "#ff6218"
GOLD = "#ffb521"
TEAL = "#00878c"
ICE = "#65fbff"
LIME = "#79ff9b"
RED = "#ff4235"
AXLE = (0, 90, 0)
FRONT = (90, 0, 0)


def track(points, ease="smooth"):
    return {"keys": [[round(t, 5), [round(n, 6) for n in p]] for t, p in points], "ease": ease}


def motion(points, angles=None, ease="smooth"):
    anim = {"move": track(points, ease)}
    if angles:
        anim["rotate"] = track(angles, ease)
    return anim


def translate(points, dx=0, dy=0, dz=0):
    return [(t, (x + dx, y + dy, z + dz)) for t, (x, y, z) in points]


class Factory:
    def __init__(self):
        self.objects = {}

    def add(self, name, shape, at, color, rot=None, anim=None, bevel=0):
        name = f"{self.group}_{name}"
        if name in self.objects:
            raise ValueError(name)
        mat = {"roughness": 0.24 if color in (STEEL, INK) else 0.36}
        if color in (ICE, LIME, RED):
            mat.update(emissive=color, emission=1.5)
        obj = {
            "shape": shape,
            "at": [round(n, 6) for n in at],
            "group": self.group,
            "material": mat,
            "color": color,
            "metallic": 0.78 if color == STEEL else 0.28,
        }
        if bevel:
            obj["ops"] = [{"op": "bevel", "edges": "all", "width": bevel, "segments": 3}]
        if rot:
            obj["rotate"] = list(rot)
        if anim:
            obj["animate"] = anim
        self.objects[name] = obj

    def box(self, name, at, size, color, bevel=0, rot=None, anim=None):
        self.add(name, ["box", *size], at, color, rot, anim, bevel)

    def cyl(self, name, at, r, h, color, rot=None, anim=None):
        self.add(name, ["cylinder", r, h], at, color, rot, anim)

    def label(self, name, at, text, size, color=WHITE):
        self.add(name, ["text3d", text, size, 0.014], at, color, FRONT)

    def platform(self):
        self.group = "deck"
        b = self.box
        b("skirt", (0, 0, -0.36), (10.84, 6.12, 0.46), INK, 0.14)
        b("band", (0, 0, -0.2), (10.96, 6.24, 0.065), ORANGE, 0.025)
        b("bed", (0, 0, -0.1), (11, 6.28, 0.18), SLATE, 0.07)
        for i in range(10):
            for j in range(5):
                b(
                    f"tile_{i}_{j}",
                    (1.08 * (i - 4.5), 1.22 * (j - 2), -0.01),
                    (1.066, 1.206, 0.04),
                    DARK,
                    0.012,
                )
        for s in (-1, 1):
            self.cyl(f"rail_{s + 1}", (0, DOCK + s * 0.51, 0.055), 0.042, 9.9, STEEL, AXLE)
            for i in range(22):
                b(f"mark_{s + 1}_{i}", (-5 + i * 0.47, DOCK + s * 0.93, 0.018), (0.31, 0.06, 0.012), GOLD)
        for i in range(30):
            b(f"grate_{i}", (i * 0.19 - 3, -3.0, 0.016), (0.09, 0.19, 0.013), INK)
        for s in (0, 1):
            for i in range(7):
                b(
                    f"vent_{s}_{i}",
                    (-4.65 + s * 8.46 + i * 0.14, -3.061, -0.389),
                    (0.065, 0.018, 0.2),
                    SLATE,
                    rot=(0, 25, 0),
                )
        self.label("plate", (0, -3.07, -0.38), "A3D  /  MICROBOT   01", 0.2)
        for i in range(4):
            self.cyl(f"foot_{i}", ((-1) ** i * 4.74, (-1) ** (i // 2) * 2.56, -0.62), 0.34, 0.18, INK)

    def conveyor(self):
        self.group = "line"
        b = self.box
        for i in range(6):
            x = -3.3 + i * 1.16
            b(f"base_{i}", (x, BELT, 0.26), (0.19, 1.1, 0.5), SLATE, 0.03)
            b(f"shoe_{i}", (x, BELT, 0.075), (0.32, 1.17, 0.11), STEEL, 0.025)
        for j in range(2):
            b(f"channel_{j}", (-0.55, BELT + 0.56 * (-1) ** j, 0.53), (6.8, 0.1, 0.32), SLATE, 0.035)
            b(f"trim_{j}", (-0.55, BELT + 0.612 * (-1) ** j, 0.64), (6.7, 0.015, 0.045), GOLD)
        for i in range(34):
            x = -3.82 + 0.196 * i
            # Slow-motion rotation of the drive train, indexed with the conveyor.
            angles = [(t, (0, -900 + 1800 * (pos - FEED) / (TEST - FEED), 0)) for t, pos in INDEX]
            axis = [(0, (x, BELT, 0.625)), (20, (x, BELT, 0.625))]
            self.cyl(f"roller_{i}", (0, 0, 0), 0.095, 1.03, STEEL, FRONT, motion(axis, angles))
            self.cyl(f"hub_{i}", (x, -0.98, 0.525), 0.06, 0.05, INK, FRONT)
            shaft = translate(axis, dy=-0.66, dz=-0.1)
            b(f"drive_{i}", (0, 0, 0), (0.078, 0.012, 0.023), GOLD, anim=motion(shaft, angles))

    def feeder(self):
        self.group = "feed"
        b = self.box
        for y, name in [(-2.72, "front"), (0.42, "back")]:
            b(name, (FEED, y, 1.42), (1.98, 0.15, 2.82), TEAL, 0.06)
        b("wall", (-5.17, -1.15, 1.42), (0.15, 3.2, 2.82), SLATE, 0.05)
        b("lintel", (-3.35, -1.15, 2.66), (0.16, 3.1, 0.4), TEAL, 0.04)
        for i, x in enumerate([-5, -3.5]):
            b(f"column_{i}", (x, -2.812, 1.39), (0.11, 0.13, 2.64), DARK, 0.025)
            b(f"light_{i}", (x, -2.887, 1.92), (0.038, 0.024, 1.24), ICE)
        b("panel", (FEED, -2.814, 1.65), (1.28, 0.11, 1.72), DARK, 0.05)
        self.label("number", (FEED, -2.88, 2.03), "01", 0.57)
        self.label("name", (FEED, -2.88, 1.58), "FEED", 0.19, GOLD)
        for i in range(5):
            b(f"slat_{i}", (FEED, -2.893, 0.96 + i * 0.093), (0.95, 0.09, 0.042), SLATE, rot=(20, 0, 0))
        b("roof", (FEED, -1.96, 2.8), (2.04, 1.7, 0.19), DARK, 0.05)
        for i in range(10):
            b(f"fin_{i}", (FEED - 0.76 + i * 0.17, -1.96, 2.92), (0.085, 1.27, 0.08), SLATE, 0.018)
        for i in range(2):
            b(f"lip_{i}", (FEED + (-1) ** i * 0.86, BELT, 2.81), (0.28, 1.55, 0.18), DARK, 0.035)
        b("bed", (FEED - 0.16, BELT, 0.355), (1.3, 1.09, 0.725), DARK, 0.025)
        # Nested shutter slats conceal the return stroke during reset.
        for i in range(10):
            closed = (-3.285 - 0.013 * i, -1.15, 2.36 - 0.238 * i)
            opened = (closed[0], -1.15, 2.64 - 0.005 * i)
            door = motion([(0, closed), (0.71, opened), (18.36, opened), (18.75, closed)])
            b(f"shutter_{i}", (0, 0, 0), (0.012, 2.98, 0.244), GOLD if i == 9 else SLATE, anim=door)
        b(
            "lift",
            (0, 0, -0.07),
            (1.14, 1.11, 0.14),
            STEEL,
            0.025,
            anim=motion(
                [
                    (0, (FEED, BELT, 2.9)),
                    (3, (FEED, BELT, 2.9)),
                    (4, (FEED, BELT, 2.28)),
                    (19.45, (FEED, BELT, 2.28)),
                    (20, (FEED, BELT, 2.9)),
                ]
            ),
        )

    def press(self):
        self.group = "press"
        b = self.box
        b("foot", (0, 0.97, 0.15), (1.84, 1.2, 0.28), DARK, 0.065)
        b("spine", (0, 0.98, 1.7), (1.2, 0.78, 3.2), TEAL, 0.1)
        b("crown", (0, 0.16, 3.22), (1.67, 1.94, 0.64), TEAL, 0.09)
        b("fascia", (0, -0.82, 3.22), (1.35, 0.08, 0.42), INK, 0.032)
        self.label("title", (0, -0.875, 3.22), "PRESS", 0.22)
        self.cyl("cap", (0, BELT, 3.69), 0.36, 0.34, STEEL)
        self.cyl("cap_trim", (0, BELT, 3.87), 0.39, 0.09, DARK)
        for i, x in enumerate([-0.74, 0.74]):
            self.cyl(f"post_{i}", (x, 0.32, 1.51), 0.08, 2.92, STEEL)
            for j, z in enumerate([0.21, 1.1, 2.76]):
                self.cyl(f"collar_{i}_{j}", (x, 0.32, z), 0.13, 0.22, DARK)
        down = motion(
            [
                (0, (0, BELT, 2.61)),
                (7.1, (0, BELT, 2.61)),
                (7.87, (0, BELT, 2.17)),
                (8.22, (0, BELT, 2.17)),
                (8.95, (0, BELT, 2.61)),
            ]
        )
        self.cyl("piston", (0, 0, 0.52), 0.205, 0.71, STEEL, anim=down)
        b("die", (0, 0, 0.16), (1.32, 0.91, 0.21), GOLD, 0.028, anim=down)
        b("pad", (0, 0, 0.034), (0.89, 0.58, 0.068), INK, 0.016, anim=down)
        for i in range(8):
            b(
                f"stripe_{i}",
                (i * 0.155 - 0.54, -0.458, 0.16),
                (0.081, 0.012, 0.188),
                INK,
                rot=(0, 26, 0),
                anim=down,
            )
        for i in range(2):
            self.cyl(f"guide_{i}", ((-1) ** i * 0.52, 0, 0.62), 0.048, 0.78, STEEL, anim=down)
            self.cyl(f"bush_{i}", ((-1) ** i * 0.52, 0, 2.89), 0.094, 0.14, DARK)

    def arm(self, side, path):
        """Two-link planar inverse kinematics with a level, independently driven tool."""
        self.group = "loader" if side < 0 else "installer"
        b = self.box
        c = self.cyl
        base = side * 3.07
        y = 0.92
        for i, (z, r, h, color) in enumerate(
            [
                (0.12, 0.68, 0.21, DARK),
                (0.33, 0.53, 0.25, STEEL),
                (0.53, 0.57, 0.2, ORANGE),
                (0.68, 0.49, 0.13, INK),
                (0.81, 0.47, 0.16, GOLD),
            ]
        ):
            c(f"base_{i}", (base, y, z), r, h, color)
        for i in range(10):
            a = math.tau * i / 10
            c(f"bolt_{i}", (base + 0.608 * math.cos(a), y + 0.608 * math.sin(a), 0.243), 0.037, 0.058, STEEL)
        b("turret", (base, y, 1.12), (0.75, 0.7, 0.64), ORANGE, 0.11)

        # Sample between tool keys to keep the rigid links joined along curved arcs.
        joints = [[], [], []]
        angles = [[], []]
        length = 1.62
        for k, (t, (x, _, z)) in enumerate(path):
            next_t, (nx, _, nz) = path[min(k + 1, len(path) - 1)]
            steps = 7 if (x, z) != (nx, nz) else 1
            for j in range(steps):
                u = j / steps
                time = t + (next_t - t) * u
                f = u * u * (3 - 2 * u)
                wx, wz = x + (nx - x) * f, z + (nz - z) * f
                dx, dz = wx - base, wz - 1.38
                mid = math.atan2(dx, dz)
                delta = side * math.acos(math.hypot(dx, dz) / (2 * length))
                a, d = mid + delta, mid - delta
                joints[0].append((time, (base, y, 1.38)))
                joints[1].append((time, (base + length * math.sin(a), y, 1.38 + length * math.cos(a))))
                joints[2].append((time, (wx, y, wz)))
                for track_keys, angle in zip(angles, (a, d)):
                    track_keys.append((time, (0, math.degrees(angle), 0)))
        for i in range(2):
            link = motion(joints[i], angles[i], "linear")
            depth = -0.29 * i
            b(f"boom_{i}", (0, depth, 0.81), (0.46, 0.32, 1.63), ORANGE, 0.085, anim=link)
            b(f"inlay_{i}", (0, depth - 0.166, 0.81), (0.23, 0.046, 0.91), DARK, 0.02, anim=link)
            b(f"stripe_{i}", (0, depth - 0.192, 0.81), (0.068, 0.012, 0.68), GOLD, anim=link)
            c(f"tube_{i}", (0.265 * side, depth, 0.81), 0.042, 1.23, STEEL, anim=link)
            for j in range(2):
                b(
                    f"clamp_{i}_{j}",
                    (0.25 * side, depth, 0.34 + 0.94 * j),
                    (0.14, 0.16, 0.086),
                    DARK,
                    0.02,
                    anim=link,
                )
        for i, points in enumerate(joints):
            axis = motion(points, ease="linear")
            for j, (off, r, h, col) in enumerate(
                [
                    (-0.14, 0.31, 0.75, DARK),
                    (-0.54, 0.26, 0.08, ORANGE),
                    (-0.591, 0.185, 0.035, STEEL),
                    (-0.62, 0.104, 0.03, INK),
                    (-0.64, 0.054, 0.019, ICE),
                ]
            ):
                c(f"joint_{i}_{j}", (0, off, 0), r, h, col, FRONT, axis)
        tool = motion(path)
        b("wrist", (0, 0.49, 0), (0.33, 1.16, 0.27), DARK, 0.052, anim=tool)
        b("wrist_cover", (0, 0.36, 0.14), (0.24, 0.81, 0.08), ORANGE, 0.025, anim=tool)
        if side < 0:
            b("gripper", (0, 0, -0.135), (1.32, 0.46, 0.22), ORANGE, 0.048, anim=tool)
            b("gripper_led", (0, -0.237, -0.13), (0.54, 0.02, 0.04), ICE, anim=tool)
            for i, sign in enumerate([-1, 1]):
                grip = [(t, (x + sign * (0.62 if 1 <= t <= 4.8 else 0.76), y, z)) for t, (x, y, z) in path]
                b(f"jaw_{i}", (0, 0, -0.405), (0.1, 0.32, 0.53), STEEL, 0.026, anim=motion(grip))
                b(f"pad_{i}", (-sign * 0.056, 0, -0.57), (0.026, 0.25, 0.17), INK, anim=motion(grip))
        else:
            c("chuck", (0, 0, -0.18), 0.245, 0.25, ORANGE, anim=tool)
            c("driver", (0, 0, -0.335), 0.17, 0.095, STEEL, anim=tool)
            c("tip", (0, 0, -0.394), 0.11, 0.04, INK, anim=tool)
            for i in range(8):
                a = math.tau * i / 8
                b(
                    f"knurl_{i}",
                    (0.24 * math.cos(a), 0.24 * math.sin(a), -0.193),
                    (0.05, 0.05, 0.175),
                    DARK,
                    anim=tool,
                )

    def shuttle(self):
        self.group = "shuttle"
        path = [
            (0, (FEED, DOCK, 0)),
            (0.75, (FEED, DOCK, 0)),
            (5, (TEST, DOCK, 0)),
            (15.8, (TEST, DOCK, 0)),
            (18.6, (FEED, DOCK, 0)),
        ]
        anim = motion(path)
        b = self.box
        b("tray", (0, 0, 0.59), (1.6, 1.57, 0.22), GOLD, 0.06, anim=anim)
        b("pad", (0, 0, 0.695), (1.34, 1.54, 0.05), SLATE, 0.02, anim=anim)
        b("chassis", (0, 0, 0.38), (1.48, 1.32, 0.29), ORANGE, 0.07, anim=anim)
        b("panel", (0, -0.694, 0.38), (0.6, 0.08, 0.18), INK, 0.03, anim=anim)
        for i in range(5):
            b(f"status_{i}", (i * 0.092 - 0.184, -0.74, 0.38), (0.055, 0.02, 0.078), LIME, anim=anim)
        for i, x in enumerate([-0.5, 0.5]):
            for j, y in enumerate([-0.69, 0.69]):
                self.cyl(f"wheel_{i}_{j}", (x, y, 0.259), 0.247, 0.18, INK, FRONT, anim)
            self.cyl(f"hub_{i}", (x, -0.803, 0.259), 0.16, 0.065, STEEL, FRONT, anim)
            roll = [(t, (0, math.degrees((px - (FEED + TEST) / 2) / 0.247), 0)) for t, (px, _, _) in path]
            b(
                f"spoke_{i}",
                (0, -0.845, 0),
                (0.21, 0.03, 0.055),
                DARK,
                anim=motion(translate(path, dx=x, dz=0.259), roll),
            )

    def robot(self, loader, installer):
        self.group = "bot"
        b = self.box
        c = self.cyl
        start = [(t, (x, BELT, 0.72)) for t, x in INDEX]
        finish = [
            (15.8, (TEST, DOCK, 0.72)),
            (18.6, (FEED, DOCK, 0.72)),
            (18.78, (FEED, DOCK, 0.72)),
            (19.15, (FEED, BELT, 0.72)),
            (20, (FEED, BELT, 0.72)),
        ]

        def walk(leg=None):
            # Alternating stance and swing, six steps with both feet together at the ends.
            frames = []
            for j in range(13):
                step, phase = divmod(j, 2)
                u = j / 12
                height = 0.036 * phase
                if leg is not None:
                    swing = step % 2 == leg
                    landing = min(6, step + (1.5 if swing else 0.5))
                    stance = max(0, step + (-0.5 if swing else 0.5))
                    u = (stance + (landing - stance) * phase / 2) / 6
                    height = 0.106 if phase and swing else 0
                frames.append((12.5 + j * 0.25, (TEST, BELT + (DOCK - BELT) * u, 0.72 + height)))
            return frames

        body = motion(start + walk() + finish)
        b("shell", (0, 0, 0.54), (0.69, 0.49, 0.49), WHITE, 0.092, anim=body)
        b("bib", (0, -0.24, 0.557), (0.45, 0.083, 0.285), TEAL, 0.039, anim=body)
        b("cell", (0, -0.291, 0.56), (0.3, 0.035, 0.152), INK, 0.016, anim=body)
        for i in range(3):
            b(f"charge_{i}", ((i - 1) * 0.083, -0.313, 0.56), (0.054, 0.015, 0.078), GOLD, anim=body)
        c("neck", (0, 0, 0.785), 0.193, 0.09, DARK, anim=body)
        for i, s in enumerate([-1, 1]):
            foot = motion(start + walk(i) + finish)
            b(f"boot_{i}", (s * 0.19, -0.038, 0.103), (0.304, 0.406, 0.15), WHITE, 0.055, anim=foot)
            b(f"sole_{i}", (s * 0.19, -0.038, 0.032), (0.307, 0.412, 0.064), INK, 0.025, anim=foot)
            c(f"shin_{i}", (s * 0.19, 0, 0.239), 0.093, 0.203, STEEL, anim=foot)
            c(f"joint_{i}", (s * 0.365, 0, 0.609), 0.136, 0.16, INK, AXLE, body)
            swing = [(t, (s * 27 * math.sin(math.pi * j / 2), 0, 0)) for j, (t, _) in enumerate(walk())]
            arm = motion(translate(start + walk() + finish, dx=s * 0.438, dz=0.61), swing)
            b(f"sleeve_{i}", (0, 0, -0.087), (0.18, 0.27, 0.33), ORANGE, 0.066, anim=arm)
            b(f"hand_{i}", (0, 0, -0.27), (0.172, 0.224, 0.155), DARK, 0.05, anim=arm)

        # The loader holds the shell until its bottom seats on the neck.
        head_path = translate([p for p in loader if p[0] <= 4.8], dz=-0.59)
        head_path += translate(start[3:] + walk() + finish[:-1], dz=1.14)
        head_path += [(19.45, (FEED, BELT, 2.59)), (20, (FEED, BELT, 3.21))]
        head = motion(head_path)
        b("head", (0, 0, 0), (0.968, 0.696, 0.62), WHITE, 0.137, anim=head)
        b("visor", (0, -0.314, -0.01), (0.824, 0.142, 0.478), INK, 0.068, anim=head)
        for i, s in enumerate([-1, 1]):
            c(f"ear_{i}", (s * 0.493, 0, 0), 0.162, 0.101, ORANGE, AXLE, head)
            c(f"earcap_{i}", (s * 0.549, 0, 0), 0.098, 0.032, DARK, AXLE, head)
            # Eyelids are implemented by sliding the emitters into the opaque visor.
            blink = [(11.88, 0.09), (12.08, 0), (12.24, 0.09), (12.38, 0)]
            eyes = [(t, (x, y + (0.09 if t < 12 or t >= 18.78 else 0), z)) for t, (x, y, z) in head_path]
            eyes += [(t, (TEST, BELT + off, 1.86)) for t, off in blink]
            b(
                f"eye_{i}",
                (s * 0.184, -0.393, 0.022),
                (0.105, 0.062, 0.188),
                ICE,
                0.029,
                anim=motion(sorted(eyes)),
            )
        # The antenna magazine reloads through a concealed return under the deck.
        antenna = translate([p for p in installer if p[0] <= 11.6], dz=-0.714)
        antenna += translate(walk() + finish[:3], dz=1.45)
        antenna += [(19, (FEED, DOCK, -0.48)), (19.55, (4.22, BELT, -0.48)), (20, (4.22, BELT, 1.74))]
        ant = motion(antenna)
        c("socket", (0, 0, 0.039), 0.104, 0.078, TEAL, anim=ant)
        c("aerial", (0, 0, 0.157), 0.029, 0.21, STEEL, anim=ant)
        self.add("beacon", ["sphere", 0.075], (0, 0, 0.225), GOLD, anim=ant)

    def magazine(self):
        self.group = "power"
        b = self.box
        b("housing", (4.22, BELT, 0.87), (1.43, 1.51, 1.73), TEAL, 0.104)
        b("top", (4.22, BELT, 1.712), (1.49, 1.56, 0.055), STEEL, 0.022)
        b("display", (4.22, -1.128, 1.183), (1.16, 0.11, 0.667), DARK, 0.047)
        self.label("title", (4.22, -1.2, 1.3), "CELL", 0.19)
        for i in range(8):
            b(f"bar_{i}", (3.81 + 0.116 * i, -1.19, 1.04), (0.076, 0.023, 0.11), LIME if i < 6 else SLATE)
            b(f"grille_{i}", (3.81 + 0.116 * i, -1.11, 0.5), (0.056, 0.04, 0.42), INK)
        for i in range(3):
            x = 3.85 + 0.37 * i
            self.cyl(f"port_{i}", (x, -0.828, 1.78), 0.131, 0.08, DARK)
            self.cyl(f"fuse_{i}", (x, -0.828, 1.887), 0.098, 0.16, GOLD)
            self.cyl(f"tip_{i}", (x, -0.828, 1.988), 0.072, 0.048, STEEL)

    def utilities(self):
        self.group = "plant"
        b = self.box
        c = self.cyl
        for i in range(8):
            x = (i - 3.5) * 1.3
            b(f"panel_{i}", (x, 2.63, 1.23), (1.274, 0.52, 2.44), SLATE, 0.045)
            b(f"trim_{i}", (x, 2.33, 2.26), (1.1, 0.08, 0.11), DARK, 0.015)
            b(f"strip_{i}", (x, 2.283, 2.26), (0.92, 0.025, 0.04), ICE)
            for j in range(5):
                b(f"vent_{i}_{j}", (x, 2.34, 0.23 + 0.088 * j), (0.99, 0.088, 0.04), INK)
        for i in range(3):
            z = 2.55 + 0.196 * i
            c(f"pipe_{i}", (0, 2.56, z), 0.076, 10.1 - 0.22 * i, [STEEL, TEAL, GOLD][i], AXLE)
            for j in range(7):
                c(f"union_{i}_{j}", ((j - 3) * 1.48, 2.56, z), 0.096, 0.13, DARK, AXLE)
        for i, x in enumerate([-3.25, -1.95, 1.95, 3.25]):
            c(f"fan_{i}", (x, 2.31, 1.47), 0.584, 0.14, INK, FRONT)
            self.add(f"rim_{i}", ["torus", 0.558, 0.04], (x, 2.21, 1.47), STEEL, FRONT)
            c(f"hub_{i}", (x, 2.173, 1.47), 0.152, 0.18, ORANGE, FRONT)
            axis = {
                "rotate": {"spin": [0, 180 * (-1) ** i, 0]},
                "move": track([(0, (x, 2.2, 1.47)), (20, (x, 2.2, 1.47))]),
            }
            for j in range(7):
                a = math.tau * j / 7
                b(
                    f"blade_{i}_{j}",
                    (0.314 * math.sin(a), 0, 0.314 * math.cos(a)),
                    (0.144, 0.047, 0.37),
                    SLATE,
                    0.021,
                    (0, math.degrees(a) + 19, 0),
                    axis,
                )
            for j in range(3):
                b(f"guard_{i}_{j}", (x, 2.072, 1.47 + (j - 1) * 0.263), (1.1, 0.023, 0.022), STEEL)
        for i, x in enumerate([-4.54, 4.54]):
            c(f"tank_{i}", (x, 1.84, 1.06), 0.45, 2.05, TEAL)
            self.add(f"dome_{i}", ["sphere", 0.45], (x, 1.84, 2.07), TEAL)
            for j, z in enumerate([0.18, 0.59, 1.83, 2.04]):
                c(f"ring_{i}_{j}", (x, 1.84, z), 0.467, 0.085, STEEL)
            c(f"valve_{i}", (x, 1.84, 2.61), 0.077, 0.25, STEEL)
            self.add(f"wheel_{i}", ["torus", 0.22, 0.034], (x, 1.84, 2.72), ORANGE)
            b(f"lever_{i}", (x, 1.84, 2.72), (0.42, 0.07, 0.042), ORANGE)
            c(f"meter_{i}", (x, 1.37, 1.38), 0.242, 0.153, DARK, FRONT)
            c(f"dial_{i}", (x, 1.286, 1.38), 0.199, 0.025, WHITE, FRONT)
            b(
                f"needle_{i}",
                (0, 0, 0.058),
                (0.028, 0.023, 0.17),
                RED,
                anim=motion(
                    [(0, (x, 1.26, 1.38)), (20, (x, 1.26, 1.38))],
                    [(t, (0, a, 0)) for t, a in [(0, -40), (7, 25), (8, 58), (12, 0), (20, -40)]],
                ),
            )
        for i, x in enumerate([-1.38, 1.36]):
            c(f"pole_{i}", (x, 0.64, 1.42), 0.043, 2.82, STEEL)
            for j, color in enumerate([LIME, GOLD, RED]):
                # A dark sleeve covers inactive segments of the stack light.
                lamp_z = 2.9 + 0.16 * j
                c(f"lamp_{i}_{j}", (x, 0.64, lamp_z), 0.112, 0.133, color)
                times = [0, 1, 3, 5.5, 7, 9, 11, 12.5, 15.8, 18.6, 20]
                states = [2, 0, 1, 0, 1, 0, 1, 0, 0, 2, 2]
                shield = [
                    (t, (1 if state != j else 0.81, 1 if state != j else 0.81, 1))
                    for t, state in zip(times, states)
                ]
                c(
                    f"shade_{i}_{j}",
                    (0, 0, 0),
                    0.115,
                    0.131,
                    DARK,
                    anim={
                        "scale": track(shield),
                        "move": track([(0, (x, 0.64, lamp_z)), (20, (x, 0.64, lamp_z))]),
                    },
                )
                c(f"trim_{i}_{j}", (x, 0.64, 2.82 + 0.16 * j), 0.118, 0.031, DARK)
            c(f"cap_{i}", (x, 0.64, 3.31), 0.115, 0.052, INK)


def build():
    factory = Factory()
    loader = [
        (t, (x, BELT, z))
        for t, x, z in [
            (0, FEED, 3.8),
            (1, FEED, 3.8),
            (1.7, FEED, 4.03),
            (3.3, PICK, 4.03),
            (4.4, PICK, 2.45),
            (4.8, PICK, 2.45),
            (5.1, PICK, 2.45),
            (6.4, PICK, 4.03),
            (10, FEED, 4.03),
            (20, FEED, 3.8),
        ]
    ]
    installer = [
        (t, (x, BELT, z))
        for t, x, z in [
            (0, 4.22, 2.454),
            (7.4, 4.22, 2.454),
            (8.8, 4.22, 3.32),
            (10.7, TEST, 3.32),
            (11.4, TEST, 2.884),
            (11.6, TEST, 2.884),
            (12.5, TEST, 3.43),
            (16, 4.22, 3.43),
            (20, 4.22, 2.454),
        ]
    ]
    factory.platform()
    factory.conveyor()
    factory.feeder()
    factory.press()
    factory.arm(-1, loader)
    factory.arm(1, installer)
    factory.shuttle()
    factory.robot(loader, installer)
    factory.magazine()
    factory.utilities()
    return {
        "mode": "solid",
        "params": {},
        "objects": factory.objects,
        "animation": {"fps": 24, "frames": 480, "clips": [{"name": "production", "duration": 20}]},
        "scene": {
            "camera": {"at": [5, -19, 9], "look": [0, 0, 1.57], "fov": 26},
            "world": {"top": "#496785", "horizon": "#98b0c1", "bottom": "#223144", "strength": 0.73},
            "lights": [
                {
                    "kind": "area",
                    "at": [-5, -6, 9],
                    "look": [0, 0, 1],
                    "size": 6,
                    "power": 980,
                    "color": "#fff2dd",
                },
                {
                    "kind": "area",
                    "at": [5, 2, 7],
                    "look": [0, 0, 1],
                    "size": 4,
                    "power": 850,
                    "color": "#cde9ff",
                },
            ],
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    result = execute_scene(parser.parse_args().project, "apply", build(), expected=0)
    print(result["file"], len(result["geometry"]), "parts")
