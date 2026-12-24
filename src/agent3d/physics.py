"""Pure-Python physics solvers (Rigid Body & Verlet Cloth) in world Z-up coordinates."""

import math

from agent3d.glb_tools import quat_mul, quat_norm, quat_rotate


def _dist(a, b):
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _rotated_half_extents(local_corners, rot):
    rpts = [quat_rotate(rot, c) for c in local_corners]
    xs, ys, zs = zip(*rpts)
    return (max(xs) - min(xs)) * 0.5, (max(ys) - min(ys)) * 0.5, (max(zs) - min(zs)) * 0.5


def run_rigid_body(op, req_obj, mesh_aabb_fn):
    """Simulate active rigid bodies against passive AABBs with rotation-aware extents."""
    frames = int(op.get("frames", 48))
    fps = float(op.get("fps", 24))
    grav = float(op.get("gravity", -9.81))
    passive_boxes = [mesh_aabb_fn(req_obj(pid)) for pid in (op.get("passive") or [])]

    for a in op["active"]:
        aid, cfg = (a, {}) if isinstance(a, str) else (a["id"], a)
        mo = req_obj(aid)
        rest = float(cfg.get("restitution", 0.45))
        fric = float(cfg.get("friction", 0.5))
        mo.recenter()
        xs, ys, zs = zip(*mo.verts)
        x0, x1, y0, y1, z0, z1 = min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)
        local_corners = [
            (x, y, z)
            for x in (x0, x1)
            for y in (y0, y1)
            for z in (z0, z1)
        ]
        pos = list(mo.translation)
        vel = [0.0, 0.0, 0.0]
        rot = mo.rotation
        ang_vel = (0.0, 0.0, 0.0)
        dt = 1.0 / (fps * 8.0)
        mo.anim_t = []
        mo.anim_r = []
        for f in range(1, frames + 1):
            t_s = (f - 1) / fps
            mo.anim_t.append((t_s, tuple(pos)))
            mo.anim_r.append((t_s, rot))
            for _ in range(8):
                vel[2] += grav * dt
                pos[0] += vel[0] * dt
                pos[1] += vel[1] * dt
                pos[2] += vel[2] * dt
                hx, hy, hz = _rotated_half_extents(local_corners, rot)
                for px0, px1, py0, py1, pz0, pz1 in passive_boxes:
                    if pos[0] + hx >= px0 and pos[0] - hx <= px1 and pos[1] + hy >= py0 and pos[1] - hy <= py1:
                        if pos[2] - hz < pz1 and pos[2] + hz > pz0 and vel[2] <= 0.0:
                            pos[2] = pz1 + hz
                            if abs(vel[2]) > 0.15:
                                vel[2] = -vel[2] * rest
                                ang_vel = (0.35 * (pos[1] * 0.2), -0.35 * (pos[0] * 0.2), 0.15)
                            else:
                                vel[2] = 0.0
                                ang_vel = (0.0, 0.0, 0.0)
                            vel[0] *= max(0.0, 1.0 - fric * dt * 8.0)
                            vel[1] *= max(0.0, 1.0 - fric * dt * 8.0)
                if any(abs(w) > 1e-4 for w in ang_vel):
                    dq = quat_norm((1.0, ang_vel[0] * dt * 0.5, ang_vel[1] * dt * 0.5, ang_vel[2] * dt * 0.5))
                    rot = quat_norm(quat_mul(dq, rot))


def run_cloth(op, req_obj, mesh_aabb_fn, local_to_world_fn, world_to_local_fn, subdivide_fn, solidify_fn):
    """Simulate Verlet cloth strictly in world Z-up coords, then transform captured frames back to local."""
    mo = req_obj(op["id"])
    frames = int(op.get("frames", 36))
    fps = float(op.get("fps", 24))
    subdiv = int(op.get("subdivide", 0))
    if subdiv > 0:
        cuts = 1 if subdiv <= 4 else 2
        mo.verts, mo.faces = subdivide_fn(mo.verts, mo.faces, cuts=cuts)
        mo.uvs = []

    world_init = [local_to_world_fn(mo, v) for v in mo.verts]
    xs, ys, zs = zip(*world_init)
    x0, x1, y0, y1, z1 = min(xs), max(xs), min(ys), max(ys), max(zs)
    tol = max(x1 - x0, y1 - y0, max(zs) - min(zs), 1e-3) * 0.06 + 1e-4
    pin_mode = op.get("pin", "none")
    pinned = set()
    if pin_mode == "corners":
        for i, v in enumerate(world_init):
            if (abs(v[0] - x0) < tol or abs(v[0] - x1) < tol) and (abs(v[1] - y0) < tol or abs(v[1] - y1) < tol):
                pinned.add(i)
    elif pin_mode == "top":
        for i, v in enumerate(world_init):
            if abs(v[2] - z1) < tol:
                pinned.add(i)

    margin = max(0.010, float(op.get("thickness", 0.0)) * 0.5)
    colliders = []
    for cid in (op.get("colliders") or []):
        cobj = req_obj(cid)
        bx0, bx1, by0, by1, bz0, bz1 = mesh_aabb_fn(cobj)
        dx, dy, dz = max(bx1 - bx0, 1e-6), max(by1 - by0, 1e-6), max(bz1 - bz0, 1e-6)
        is_sphere = (max(dx, dy, dz) / min(dx, dy, dz) < 1.25) and (len(cobj.faces) >= 48)
        if is_sphere:
            colliders.append((
                "sphere",
                ((bx0 + bx1) * 0.5, (by0 + by1) * 0.5, (bz0 + bz1) * 0.5),
                (dx + dy + dz) / 6.0 + margin,
            ))
        else:
            colliders.append(("box", (bx0, bx1, by0, by1, bz0, bz1), margin))

    edges = set()
    for a, b, c in mo.faces:
        for u, v in ((a, b), (b, c), (c, a)):
            edges.add((u, v) if u < v else (v, u))
    constraints = [(u, v, _dist(world_init[u], world_init[v])) for u, v in edges]

    cur = [list(v) for v in world_init]
    prev = [list(v) for v in world_init]
    dt = 1.0 / fps
    stiff = max(0.2, min(0.98, float(op.get("stiffness", 15.0)) / 30.0))
    damp = 0.96
    n_samples = int(op.get("samples", 6))
    step = max(1, (frames - 1) // max(1, n_samples - 1))
    sample_frames = sorted(set([1] + list(range(1 + step, frames, step)) + [frames]))
    captured_world = {1: [tuple(p) for p in cur]}

    for f in range(2, frames + 1):
        for i in range(len(cur)):
            if i in pinned:
                continue
            vx = (cur[i][0] - prev[i][0]) * damp
            vy = (cur[i][1] - prev[i][1]) * damp
            vz = (cur[i][2] - prev[i][2]) * damp
            prev[i][0], prev[i][1], prev[i][2] = cur[i][0], cur[i][1], cur[i][2]
            cur[i][0] += vx
            cur[i][1] += vy
            cur[i][2] += vz - 9.81 * dt * dt * 0.6
        for _ in range(4):
            for u, v, rest_l in constraints:
                dx = cur[v][0] - cur[u][0]
                dy = cur[v][1] - cur[u][1]
                dz = cur[v][2] - cur[u][2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz) or 1e-6
                diff = (d - rest_l) / d * 0.5 * stiff
                if u not in pinned:
                    cur[u][0] += dx * diff
                    cur[u][1] += dy * diff
                    cur[u][2] += dz * diff
                if v not in pinned:
                    cur[v][0] -= dx * diff
                    cur[v][1] -= dy * diff
                    cur[v][2] -= dz * diff
            for i in range(len(cur)):
                if i in pinned:
                    continue
                px, py, pz = cur[i]
                for ctype, data, r_or_m in colliders:
                    if ctype == "sphere":
                        cx, cy, cz = data
                        dx, dy, dz = px - cx, py - cy, pz - cz
                        d = math.sqrt(dx * dx + dy * dy + dz * dz)
                        if d < r_or_m:
                            if d < 1e-8:
                                px, py, pz = cx, cy, cz + r_or_m
                            else:
                                s = r_or_m / d
                                px, py, pz = cx + dx * s, cy + dy * s, cz + dz * s
                    else:
                        bx0, bx1, by0, by1, bz0, bz1 = data
                        m = r_or_m
                        if (bx0 - m) <= px <= (bx1 + m) and (by0 - m) <= py <= (by1 + m) and (bz0 - m) <= pz <= (bz1 + m):
                            pz = max(pz, bz1 + m)
                cur[i][0], cur[i][1], cur[i][2] = px, py, pz
        if f in sample_frames:
            captured_world[f] = [tuple(p) for p in cur]

    captured_local = {
        f: [world_to_local_fn(mo, p) for p in pts]
        for f, pts in captured_world.items()
    }

    if op.get("mode", "animate") == "drape":
        mo.verts = captured_local[frames]
        thickness = float(op.get("thickness", 0.0))
        if thickness > 0:
            mo.verts, mo.faces = solidify_fn(mo.verts, mo.faces, thickness)
        mo.update_open()
    else:
        for k in list(mo.shape_keys):
            if k.startswith("cloth_"):
                mo.shape_keys.pop(k, None)
                mo.sk_values.pop(k, None)
                mo.sk_anims.pop(k, None)
        mo.verts = captured_local[1]
        non_basis = [f for f in sample_frames if f != 1]
        for f in non_basis:
            skn = f"cloth_{f}"
            mo.shape_keys[skn] = captured_local[f]
            mo.sk_values[skn] = 0.0
            mo.sk_anims[skn] = [((tf - 1.0) / fps, 1.0 if tf == f else 0.0) for tf in sample_frames]
        mo.update_open()
