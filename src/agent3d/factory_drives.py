"""Finite-force factory mechanisms and reference trajectories, in SI units."""

from xml.etree import ElementTree as ET

import numpy as np

LINK = 1.62
# Centre and half-extents of removable test stops. A separate collision bit
# isolates each stop from the product and from the neighbouring stations.
STOPS = {
    "loader": ((-3.10, -0.35, 4.03), (0.08, 0.28, 0.32)),
    "press": ((0.37, -0.52, 2.32), (0.06, 0.12, 0.065)),
    "installer": ((3.12, -0.35, 3.32), (0.08, 0.28, 0.32)),
    "pallet": ((-2.60, -0.35, 0.70), (0.05, 0.38, 0.085)),
}
BITS = {name: 4 << i for i, name in enumerate(STOPS)}


def xyz(v):
    return " ".join(map(str, v))


def sample(obj, times, channel="move"):
    keys = obj["animate"][channel]["keys"]
    t = np.array([k[0] for k in keys])
    p = np.array([k[1] for k in keys])
    i = np.clip(np.searchsorted(t, times) - 1, 0, len(t) - 2)
    u = np.clip((times - t[i]) / (t[i + 1] - t[i]), 0, 1)[:, None]
    return p[i] + u * u * (3 - 2 * u) * (p[i + 1] - p[i])


def add_drives(xml, objects, times, belt):
    world = xml.find("worldbody")
    actuators = ET.SubElement(xml, "actuator")
    targets = []
    groups = []
    lead = []

    def drive(body, group, axis, target, kp, kv, limit, inertia=0):
        name = body.get("name")
        ET.SubElement(
            body,
            "joint",
            name=name,
            type="hinge" if axis == "y" else "slide",
            axis={"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}[axis],
            armature=str(inertia),
        )
        ET.SubElement(
            actuators,
            "position",
            name=name,
            joint=name,
            kp=str(kp),
            kv=str(kv),
            forcelimited="true",
            forcerange=f"{-limit} {limit}",
        )
        targets.append(target)
        groups.append(group)
        lead.append(kv / kp)

    def box(body, name, size, mass, pos=(0, 0, 0), stop=None, product=True):
        ET.SubElement(
            body,
            "geom",
            name=name,
            size=xyz(size),
            mass=str(mass),
            pos=xyz(pos),
            contype="2",
            conaffinity=str((1 if product else 0) | BITS.get(stop, 0)),
        )

    def link(parent, name, pos):
        return ET.SubElement(parent, "body", name=name, pos=xyz(pos), gravcomp="1")

    # Anticipate high-speed impacts within 1 mm of the rigid stop surface.
    for name, (_, half) in STOPS.items():
        stop = ET.SubElement(world, "body", mocap="true", name="stop_" + name, pos="0 0 -10")
        ET.SubElement(
            stop,
            "geom",
            name="stop_" + name,
            size=xyz(half),
            margin="0.001",
            contype=str(BITS[name]),
            conaffinity="0",
        )

    for name, part, axis, mass, kp, kv, limit in [
        ("pallet", "line_pallet", 0, 16, 45000, 1700, 320),
        ("press", "press_pad", 2, 22, 180000, 3500, 480),
        ("shuttle", "shuttle_pad", 0, 24, 60000, 2400, 520),
        ("lift", "feed_lift", 2, 9, 95000, 1700, 250),
    ]:
        obj = objects[part]
        points = sample(obj, times)
        origin = points[0].copy()
        origin[axis] = 0
        body = link(world, name, origin)
        drive(body, name, "x" if axis == 0 else "z", points[:, axis], kp, kv, limit)
        box(body, name, np.array(obj["shape"][1:]) / 2, mass, obj["at"], name)

    for side, name in ((-1, "loader"), (1, "installer")):
        base = 3.07 * side
        path = sample(objects[name + "_wrist"], times)
        if name == "installer":
            # Two millimetres of compliant insertion travel at the socket.
            path[:, 2] -= (
                0.002 * np.clip((times - 11.2) / 0.2, 0, 1) * np.clip((11.8 - times) / 0.2, 0, 1)
            )
        dx, dz = path[:, 0] - base, path[:, 2] - 1.38
        mid = np.arctan2(dx, dz)
        bend = side * np.arccos(np.clip(np.hypot(dx, dz) / (2 * LINK), 0, 1))
        # Relative hinge angles. Wrist cancels the two boom rotations.
        upper = link(world, name + "_upper", (base, 0.92, 1.38))
        drive(upper, name, "y", mid + bend, 280000, 6900, 620, 6)
        box(upper, name + "_upper", (0.23, 0.16, LINK / 2), 5, (0, 0, LINK / 2), product=False)
        lower = link(upper, name + "_lower", (0, 0, LINK))
        drive(lower, name, "y", -2 * bend, 150000, 3200, 340, 3)
        box(lower, name + "_lower", (0.23, 0.16, LINK / 2), 3, (0, -0.29, LINK / 2), product=False)
        tool = link(lower, name + "_tool", (0, belt - 0.92, LINK))
        drive(tool, name, "y", bend - mid, 45000, 600, 120, 1.2)
        box(tool, name + "_wrist", (0.165, 0.58, 0.135), 1.2, (0, 0.49, 0), name)
        if name == "loader":
            box(tool, "gripper", (0.66, 0.23, 0.11), 0.7, (0, 0, -0.135))
            for i, jaw in enumerate(("left", "right")):
                obj = objects[f"loader_pad_{i}"]
                gap = sample(obj, times)[:, 0] - path[:, 0]
                # Close against the ear caps with a small spring preload.
                gap -= np.sign(gap) * 0.0015 * np.clip((0.76 - np.abs(gap)) / 0.1, 0, 1)
                finger = link(tool, jaw, (0, 0, 0))
                drive(finger, name, "x", gap, 36000, 230, 85)
                box(finger, jaw, np.array(obj["shape"][1:]) / 2, 0.5, obj["at"])
        else:
            box(tool, "tip", (0.078, 0.078, 0.02), 0.35, objects["installer_tip"]["at"])

    ET.SubElement(ET.SubElement(xml, "contact"), "exclude", body1="world", body2="pallet")
    return np.column_stack(targets), np.array(lead), groups


def mechanism_parts(objects):
    """Match the rigid pieces of each moving assembly to its joint frame."""
    parts = {}
    for name, obj in objects.items():
        group = obj.get("group")
        if "animate" not in obj:
            continue
        if name == "line_pallet":
            parts[name] = "pallet"
        elif name == "feed_lift":
            parts[name] = "lift"
        elif group in ("press", "shuttle"):
            parts[name] = group
        elif group in ("loader", "installer"):
            part = name[len(group) + 1 :]
            if part.startswith(("pad_", "jaw_")):
                parts[name] = ("left", "right")[int(part[-1])]
            elif part.startswith(("boom_", "inlay_", "stripe_", "tube_", "clamp_", "joint_")):
                parts[name] = group + ("_upper", "_lower", "_tool")[int(part.split("_")[1])]
            else:
                parts[name] = group + "_tool"
    return parts
