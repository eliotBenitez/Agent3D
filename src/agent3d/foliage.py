"""Reusable procedural alpine vegetation generator (Stage E).

Creates multi-species (spruce, pine, larch) tree prototypes with tapered trunks,
branching tiers, and needle/foliage clusters in 3 LOD levels, plus shrubs,
fallen logs, and riverbank reeds.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class FoliageProto:
    buckets: dict[str, tuple[list, list, list]] = field(default_factory=dict)

    def _b(self, mat: str):
        return self.buckets.setdefault(mat, ([], [], []))

    def tri(self, mat: str, a, b, c, uv=((0.0, 0.0), (1.0, 0.0), (0.5, 1.0))):
        vs, uvs, fs = self._b(mat)
        n = len(vs)
        vs.extend((a, b, c))
        uvs.extend(uv)
        fs.append((n, n + 1, n + 2))

    def quad(self, mat: str, a, b, c, d, uv=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        vs, uvs, fs = self._b(mat)
        n = len(vs)
        vs.extend((a, b, c, d))
        uvs.extend(uv)
        fs.append((n, n + 1, n + 2))
        fs.append((n, n + 2, n + 3))

    def cone(self, mat: str, cx: float, cy: float, z0: float, z1: float, r0: float, r1: float, segs: int = 7, phase: float = 0.0, jag: float = 0.0):
        bot, top = [], []
        for i in range(segs):
            a = phase + (2.0 * math.pi * i) / segs
            j = 1.0 + jag * math.sin(i * 2.7 + phase * 3.1)
            ca, sa = math.cos(a), math.sin(a)
            bot.append((cx + r0 * j * ca, cy + r0 * j * sa, z0))
            top.append((cx + r1 * ca, cy + r1 * sa, z1))
        for i in range(segs):
            ni = (i + 1) % segs
            if r1 > 1e-4:
                self.quad(mat, bot[i], bot[ni], top[ni], top[i])
            else:
                self.tri(mat, bot[i], bot[ni], top[0])
        if r0 > 1e-4:
            cb = (cx, cy, z0)
            for i in range(segs):
                ni = (i + 1) % segs
                self.tri(mat, cb, bot[ni], bot[i])

    def _bough_spray(self, leaf_mat: str, z_base: float, ang: float, length: float, width: float, droop: float, segs: int = 3) -> None:
        """Build an arched multi-segment needle frond/bough spray (organic silhouette, NOT a flat cone)."""
        ca, sa = math.cos(ang), math.sin(ang)
        px, py = -sa, ca
        for s in range(segs):
            t0 = s / segs
            t1 = (s + 1) / segs
            r0 = length * t0
            r1 = length * t1
            z0 = z_base - droop * (t0 * t0)
            z1 = z_base - droop * (t1 * t1)
            w0 = width * math.sin(0.2 + 0.8 * math.pi * t0 * 0.82)
            w1 = width * math.sin(0.2 + 0.8 * math.pi * t1 * 0.82) * (1.0 - 0.55 * t1)
            zc0 = z0 + 0.16 * w0
            zc1 = z1 + 0.16 * w1
            # Left & right V-folded needle planes
            p0l = (r0 * ca - w0 * px, r0 * sa - w0 * py, z0)
            p0c = (r0 * ca, r0 * sa, zc0)
            p0r = (r0 * ca + w0 * px, r0 * sa + w0 * py, z0)
            p1l = (r1 * ca - w1 * px, r1 * sa - w1 * py, z1)
            p1c = (r1 * ca, r1 * sa, zc1)
            p1r = (r1 * ca + w1 * px, r1 * sa + w1 * py, z1)
            self.quad(leaf_mat, p0l, p1l, p1c, p0c, ((0.0, t0), (0.0, t1), (0.5, t1), (0.5, t0)))
            self.quad(leaf_mat, p0c, p1c, p1r, p0r, ((0.5, t0), (0.5, t1), (1.0, t1), (1.0, t0)))
            # Underside thickness fin for grazing silhouettes & shadows
            self.tri(leaf_mat, p0c, p1c, (r0 * ca, r0 * sa, z0 - 0.12 * w0))

    def tri_count(self) -> int:
        return sum(len(fs) for _, _, fs in self.buckets.values())


def build_tree_prototype(species: str = "spruce", lod: int = 0, seed: int = 101) -> FoliageProto:
    """Build a single tree prototype in local space (base at Z=0, unit height ~8–11m).

    E03: LOD0 uses tapered multi-segment trunks, flared roots, primary branch arms,
    and arched multi-segment bough sprays (~1,100–1,400 tris/tree -> >5M instanced tris in stress!).
    """
    rng = random.Random(seed)
    fp = FoliageProto()

    if species == "spruce":
        h = 10.6
        r_trunk = 0.34
        tiers = 9 if lod == 0 else (5 if lod == 1 else 3)
        boughs_per_tier = 8 if lod == 0 else (5 if lod == 1 else 0)
        segs = 10 if lod == 0 else (6 if lod == 1 else 5)
        leaf_mat = "pine_dark"
    elif species == "pine":
        h = 9.4
        r_trunk = 0.30
        tiers = 8 if lod == 0 else (4 if lod == 1 else 3)
        boughs_per_tier = 7 if lod == 0 else (4 if lod == 1 else 0)
        segs = 9 if lod == 0 else (5 if lod == 1 else 4)
        leaf_mat = "pine_mid"
    else:  # larch (autumn/olive alpine contrast)
        h = 8.6
        r_trunk = 0.25
        tiers = 8 if lod == 0 else (4 if lod == 1 else 3)
        boughs_per_tier = 7 if lod == 0 else (4 if lod == 1 else 0)
        segs = 9 if lod == 0 else (5 if lod == 1 else 4)
        leaf_mat = "larch_olive"

    # Multi-segment tapered trunk + flared base buttress
    fp.cone("bark", 0.0, 0.0, -0.35, h * 0.14, r_trunk * 1.45, r_trunk * 0.92, segs=max(5, segs - 1))
    fp.cone("bark", 0.0, 0.0, h * 0.14, h * 0.52, r_trunk * 0.92, r_trunk * 0.52, segs=max(5, segs - 1))
    fp.cone("bark", 0.0, 0.0, h * 0.52, h * 0.90, r_trunk * 0.52, 0.04, segs=max(4, segs - 2))

    # Branching foliage whorls
    z_start = h * (0.18 if species != "pine" else 0.28)
    span = h * 0.78
    for i in range(tiers):
        t = i / max(1, tiers - 1)
        z0 = z_start + t * span * 0.85
        rad = (2.65 if species == "spruce" else 2.35) * (1.0 - 0.72 * t)
        phase = rng.uniform(0.0, math.tau)
        if lod == 2:
            tier_h = (span / max(tiers, 2)) * 2.1 * (1.0 - 0.35 * t)
            fp.cone(leaf_mat, 0.0, 0.0, z0, z0 + tier_h, rad, 0.04, segs=segs, phase=phase, jag=0.10)
        elif lod == 1:
            tier_h = (span / max(tiers, 2)) * 1.9 * (1.0 - 0.36 * t)
            fp.cone(leaf_mat, 0.0, 0.0, z0, z0 + tier_h, rad * 0.72, 0.05, segs=segs, phase=phase, jag=0.15)
            for b in range(boughs_per_tier):
                ang = phase + b * (math.tau / boughs_per_tier) + rng.uniform(-0.18, 0.18)
                fp._bough_spray(leaf_mat, z0 + 0.18, ang, rad * 1.05, rad * 0.36, 0.45 * (1.0 - 0.5 * t), segs=2)
        else:
            # LOD0: Rich organic crown with drooping branch arms & secondary sprays
            for b in range(boughs_per_tier):
                ang = phase + b * (math.tau / boughs_per_tier) + rng.uniform(-0.22, 0.22)
                blen = rad * rng.uniform(0.92, 1.18)
                bwid = max(0.32, rad * 0.34)
                droop = (0.62 if species == "spruce" else 0.32) * (1.0 - 0.55 * t)
                fp._bough_spray(leaf_mat, z0 + rng.uniform(-0.12, 0.18), ang, blen, bwid, droop, segs=3)
                # Subtle sub-bough twig fork on lower 2/3 of crown
                if t < 0.72:
                    fp._bough_spray(leaf_mat, z0 + 0.26, ang + 0.28, blen * 0.72, bwid * 0.68, droop * 0.75, segs=2)
            # Small inner crown core to prevent see-through trunk gaps
            fp.cone(leaf_mat, 0.0, 0.0, z0 - 0.1, z0 + (span / max(tiers, 2)) * 1.35, rad * 0.42, 0.04, segs=5, phase=phase, jag=0.12)
    # Leader spire tip
    fp.cone(leaf_mat, 0.0, 0.0, h * 0.84, h * 1.02, 0.48, 0.02, segs=5)
    return fp


def build_shrub_prototype(lod: int = 0, seed: int = 7) -> FoliageProto:
    fp = FoliageProto()
    segs = 7 if lod == 0 else 5
    fp.cone("pine_mid", 0.0, 0.0, -0.08, 0.85, 0.72, 0.18, segs=segs, jag=0.22)
    if lod == 0:
        fp.cone("pine_dark", 0.32, 0.18, -0.05, 0.65, 0.52, 0.14, segs=5, phase=0.9, jag=0.18)
    return fp
