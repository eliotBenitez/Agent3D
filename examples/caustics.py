"""Render a glass ball lit by one small lamp with the Agent3D CPU renderer."""

import argparse
import math
import tempfile
from pathlib import Path

from agent3d.glb_tools import write_scene_glb
from agent3d.hybrid import render_blend_photo
from agent3d.mesh_stage import _MeshObj


def glass_ball(height=0.55, radius=0.55, ior=1.5, rings=72, tint=None):
    """A closed dielectric with smooth normals and two single-vertex poles."""
    vertices = [(0, 0, height + radius)]
    faces = []
    sides = 2 * rings
    for ring in range(1, rings):
        theta = math.pi * ring / rings
        r = radius * math.sin(theta)
        z = height + radius * math.cos(theta)
        start = len(vertices)
        for i in range(sides):
            phi = math.tau * i / sides
            vertices.append((r * math.cos(phi), r * math.sin(phi), z))
            a, b = start + i, start + (i + 1) % sides
            if ring == 1:
                faces.append((0, a, b))
            else:
                faces.extend([(a - sides, a, b), (a - sides, b, b - sides)])
            if ring == rings - 1:
                faces.append((start + sides, b, a))
    vertices.append((0, 0, height - radius))
    extensions = {
        "KHR_materials_transmission": {"transmissionFactor": 1.0},
        "KHR_materials_ior": {"ior": ior},
    }
    if tint:
        extensions["KHR_materials_volume"] = {"attenuationDistance": 1, "attenuationColor": tint}
    return _MeshObj(
        "p_ball",
        vertices,
        faces,
        {
            "name": "m_glass",
            "extensions": extensions,
            "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.045},
        },
    )


def plane(name, corners, color, emission=None):
    return _MeshObj(
        "p_" + name,
        corners,
        [(0, 1, 2), (0, 2, 3)],
        {
            "name": "m_" + name,
            "emissiveFactor": emission or [0, 0, 0],
            "pbrMetallicRoughness": {
                "metallicFactor": 0,
                "roughnessFactor": 0.72,
                "baseColorFactor": [*color, 1],
            },
        },
    )


def inlay():
    # Brass lines seen through the ball provide a reference for refraction.
    vertices, faces = [], []
    for i in range(-9, 10):
        for x, y in ((1, 0), (0, 1)):
            a = len(vertices)
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                t = (i + 0.48) * 0.48 + 0.002 * u
                vertices.append((x * t - y * v * 5, y * t + x * v * 5, 0.0004))
            faces.extend([(a, a + 1, a + 2), (a, a + 2, a + 3)])
    return _MeshObj(
        "p_inlay",
        vertices,
        faces,
        {
            "name": "m_brass",
            "pbrMetallicRoughness": {
                "metallicFactor": 0.45,
                "roughnessFactor": 0.43,
                "baseColorFactor": [0.53, 0.34, 0.16, 1],
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", default="1440x900")
    parser.add_argument("--spp", type=int, default=64)
    args = parser.parse_args()
    objects = [
        glass_ball(tint=[0.25, 0.82, 0.86], rings=128),
        plane("floor", [(-8, -8, 0), (8, -8, 0), (8, 8, 0), (-8, 8, 0)], [0.18, 0.195, 0.21]),
        inlay(),
        # Studio strip reflections make the curvature legible.
        plane(
            "strip",
            [(-2, -2, 1.3), (-1.7, -2, 1.3), (-1.7, -2, 3.8), (-2, -2, 3.8)],
            [0] * 3,
            [5, 6, 7],
        ),
        plane(
            "rim", [(1.4, 2, 1.3), (3.4, 2, 1.3), (3.4, 2, 1.6), (1.4, 2, 1.6)], [0] * 3, [3, 4, 5]
        ),
    ]
    scene = {
        "camera": {"at": [1.45, -4.2, 2.4], "look": [0.37, -0.1, 0.42], "fov": 21},
        "render": {"engine": "agent3d", "caustic_photons": 1000000, "caustic_radius": 0.012},
        "world": {"strength": 0.22, "top": "#475573", "horizon": "#c7ddee", "bottom": "#344357"},
        "lights": [
            {
                "kind": "point",
                "at": [-3.5, 1.2, 3.75],
                "power": 720,
                "size": 0.21,
                "color": "#fff0d9",
            }
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        model = Path(td) / "ball.glb"
        write_scene_glb(objects, model)
        render_blend_photo(model, {"scene": scene}, args.output, size=args.size, spp=args.spp)


if __name__ == "__main__":
    main()
