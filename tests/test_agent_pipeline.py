"""Tests for agent-facing pipeline upgrades:
1. Embedded PBR texture preservation through GLB import_mesh (images, textures, samplers, TEXCOORD_0)
2. Local file path import in execute_scene / MCP import_mesh (no base64 bloat)
3. Self-describing catalog action in execute_scene and MCP server (works on empty project)
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image

from agent3d.assembly import Engine, execute_scene
from agent3d.glb_tools import export_glb_to_obj_dir, read_glb, write_glb


def _make_png(rgb: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    img = Image.new("RGB", (8, 8), rgb)
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_textured_cube_glb(path: Path, albedo_rgb: tuple[int, int, int], normal_rgb: tuple[int, int, int]) -> dict[str, bytes]:
    """Build a minimal closed manifold textured cube GLB 2.0 with baseColorTexture + normalTexture."""
    s = 0.08
    # 8 cube corners (glTF Y-up)
    verts = [
        (-s, -s, -s), (s, -s, -s), (s, s, -s), (-s, s, -s),
        (-s, -s, s), (s, -s, s), (s, s, s), (-s, s, s),
    ]
    uvs = [
        (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
        (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
    ]
    # Outward-wound triangles (CCW)
    faces = [
        (0, 2, 1), (0, 3, 2),  # back (-Z)
        (4, 5, 6), (4, 6, 7),  # front (+Z)
        (0, 1, 5), (0, 5, 4),  # bottom (-Y)
        (3, 6, 2), (3, 7, 6),  # top (+Y)
        (0, 4, 7), (0, 7, 3),  # left (-X)
        (1, 2, 6), (1, 6, 5),  # right (+X)
    ]

    buf = bytearray()

    def pad4():
        rem = len(buf) % 4
        if rem:
            buf.extend(b"\x00" * (4 - rem))

    def add_bv(raw: bytes, target: int | None = None) -> int:
        pad4()
        off = len(buf)
        buf.extend(raw)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    buffer_views: list[dict] = []
    pos_bytes = struct.pack(f"<{len(verts) * 3}f", *[c for v in verts for c in v])
    uv_bytes = struct.pack(f"<{len(uvs) * 2}f", *[c for uv in uvs for c in uv])
    idx_bytes = struct.pack(f"<{len(faces) * 3}H", *[i for f in faces for i in f])

    albedo_png = _make_png(albedo_rgb)
    normal_png = _make_png(normal_rgb)

    bv_pos = add_bv(pos_bytes, target=34962)
    bv_uv = add_bv(uv_bytes, target=34962)
    bv_idx = add_bv(idx_bytes, target=34963)
    bv_albedo = add_bv(albedo_png)
    bv_normal = add_bv(normal_png)

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "textured_cube", "mesh": 0}],
        "meshes": [
            {
                "name": "textured_cube",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "TEXCOORD_0": 1},
                        "indices": 2,
                        "material": 0,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "orig_mat",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.4,
                },
                "normalTexture": {"index": 1},
            }
        ],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "images": [
            {"bufferView": bv_albedo, "mimeType": "image/png"},
            {"bufferView": bv_normal, "mimeType": "image/png"},
        ],
        "textures": [
            {"source": 0, "sampler": 0},
            {"source": 1, "sampler": 0},
        ],
        "accessors": [
            {
                "bufferView": bv_pos,
                "componentType": 5126,
                "count": len(verts),
                "type": "VEC3",
                "min": [-s, -s, -s],
                "max": [s, s, s],
            },
            {
                "bufferView": bv_uv,
                "componentType": 5126,
                "count": len(uvs),
                "type": "VEC2",
            },
            {
                "bufferView": bv_idx,
                "componentType": 5123,
                "count": len(faces) * 3,
                "type": "SCALAR",
            },
        ],
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(buf)}],
    }
    write_glb(gltf, bytes(buf), out_path=path)
    return {"albedo": albedo_png, "normal": normal_png}


def _extract_image_from_glb(gltf: dict, bin_bytes: bytes, tex_idx: int) -> bytes:
    tex = gltf["textures"][tex_idx]
    img = gltf["images"][tex["source"]]
    bv = gltf["bufferViews"][img["bufferView"]]
    off = bv.get("byteOffset", 0)
    ln = bv["byteLength"]
    return bytes(bin_bytes[off : off + ln])


class TestAgentPipeline(unittest.TestCase):
    def test_import_two_textured_glbs_by_path_preserves_pbr_and_remaps_indices(self):
        engine = Engine()
        try:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                glb_a = td_p / "asset_a.glb"
                glb_b = td_p / "asset_b.glb"
                pngs_a = _make_textured_cube_glb(glb_a, (220, 40, 40), (128, 128, 255))
                pngs_b = _make_textured_cube_glb(glb_b, (40, 200, 90), (120, 130, 250))

                root = td_p / "proj"
                base_doc = {
                    "mode": "solid",
                    "params": {},
                    "objects": {
                        "base": {"shape": ["box", 0.6, 0.4, 0.04], "at": [0.0, 0.0, -0.02]},
                    },
                }
                res1 = execute_scene(root, "apply", base_doc, 0, engine)
                self.assertEqual(res1["revision"], 1)

                res2 = execute_scene(
                    root,
                    "import_mesh",
                    {"path": str(glb_a), "id": "prop_a", "at": [-0.15, 0.0, 0.08]},
                    1,
                    engine,
                )
                self.assertEqual(res2["revision"], 2)

                # Second import with explicit color override must still preserve its embedded textures
                res3 = execute_scene(
                    root,
                    "import_mesh",
                    {
                        "path": str(glb_b),
                        "id": "prop_b",
                        "at": [0.15, 0.0, 0.08],
                        "color": "#3388ff",
                    },
                    2,
                    engine,
                )
                self.assertEqual(res3["revision"], 3)

                gltf, bin_bytes = read_glb(root / res3["file"])
                self.assertEqual(len(gltf["images"]), 4)
                self.assertEqual(len(gltf["textures"]), 4)
                self.assertEqual(len(gltf["samplers"]), 2)

                nodes_by_name = {n["name"]: n for n in gltf["nodes"]}
                for oid, expected_pngs in (("prop_a", pngs_a), ("prop_b", pngs_b)):
                    node = nodes_by_name[f"p_{oid}"]
                    prim = gltf["meshes"][node["mesh"]]["primitives"][0]
                    self.assertIn("TEXCOORD_0", prim["attributes"])
                    mat = gltf["materials"][prim["material"]]
                    self.assertEqual(mat["name"], f"m_{oid}")
                    albedo_idx = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
                    normal_idx = mat["normalTexture"]["index"]
                    self.assertEqual(_extract_image_from_glb(gltf, bin_bytes, albedo_idx), expected_pngs["albedo"])
                    self.assertEqual(_extract_image_from_glb(gltf, bin_bytes, normal_idx), expected_pngs["normal"])

                # Confirm color override updated baseColorFactor on prop_b without dropping textures
                mat_b_idx = gltf["meshes"][nodes_by_name["p_prop_b"]["mesh"]]["primitives"][0]["material"]
                mat_b = gltf["materials"][mat_b_idx]
                self.assertIn("baseColorFactor", mat_b["pbrMetallicRoughness"])
                self.assertIn("baseColorTexture", mat_b["pbrMetallicRoughness"])
        finally:
            engine.close()

    def test_mcp_catalog_and_path_import_end_to_end(self):
        async def run():
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                proj = td_p / "empty_proj"
                glb = td_p / "hero_prop.glb"
                pngs = _make_textured_cube_glb(glb, (240, 180, 30), (128, 128, 255))

                params = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "agent3d.server", str(proj)],
                    env={k: os.environ[k] for k in ("BOB", "PATH", "PYTHONPATH") if k in os.environ},
                )
                async with stdio_client(params) as streams, ClientSession(*streams) as client:
                    await client.initialize()

                    # 1. catalog works on an empty project directory without expected
                    cat_res = await client.call_tool("assembly", {"action": "catalog"})
                    self.assertFalse(cat_res.is_error, cat_res.content)
                    cat = json.loads(cat_res.content[0].text)
                    self.assertTrue(cat["pbr_textures_preserved"])
                    self.assertIn("glb", cat["import_formats"])
                    self.assertIn("titanium", cat["materials"])
                    self.assertIn("product_white", cat["scenes"])
                    self.assertGreaterEqual(len(cat["assets"]), 8)

                    # 2. apply base scene
                    base_doc = {
                        "mode": "solid",
                        "params": {},
                        "objects": {
                            "pedestal": {"shape": ["box", 0.5, 0.5, 0.04], "at": [0.0, 0.0, -0.02]},
                        },
                    }
                    app_res = await client.call_tool(
                        "assembly", {"action": "apply", "expected": 0, "data": base_doc}
                    )
                    self.assertFalse(app_res.is_error, app_res.content)

                    # 3. import_mesh via local path (no base64)
                    imp_res = await client.call_tool(
                        "assembly",
                        {
                            "action": "import_mesh",
                            "expected": 1,
                            "data": {"path": str(glb), "id": "textured_prop", "at": [0.0, 0.0, 0.08]},
                        },
                    )
                    self.assertFalse(imp_res.is_error, imp_res.content)
                    imp_data = json.loads(imp_res.content[0].text)
                    self.assertEqual(imp_data["revision"], 2)

                    gltf, bin_bytes = read_glb(proj / imp_data["file"])
                    nodes_by_name = {n["name"]: n for n in gltf["nodes"]}
                    prim = gltf["meshes"][nodes_by_name["p_textured_prop"]["mesh"]]["primitives"][0]
                    mat = gltf["materials"][prim["material"]]
                    albedo_idx = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
                    self.assertEqual(_extract_image_from_glb(gltf, bin_bytes, albedo_idx), pngs["albedo"])

        asyncio.run(run())

    def test_render_photo_displays_imported_glb_pbr_texture(self):
        engine = Engine()
        try:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                glb = td_p / "red_prop.glb"
                _make_textured_cube_glb(glb, (235, 30, 30), (128, 128, 255))

                root = td_p / "proj"
                base_doc = {
                    "mode": "solid",
                    "params": {},
                    "objects": {
                        "floor": {
                            "shape": ["box", 0.5, 0.5, 0.02],
                            "at": [0.0, 0.0, -0.01],
                            "material": {"preset": "concrete"},
                        }
                    },
                }
                execute_scene(root, "apply", base_doc, 0, engine)
                res2 = execute_scene(
                    root,
                    "import_mesh",
                    {"path": str(glb), "id": "red_cube", "at": [0.0, 0.0, 0.08]},
                    1,
                    engine,
                )
                execute_scene(
                    root,
                    "material",
                    {"scene_preset": "studio"},
                    2,
                    engine,
                )
                rev_glb = root / res2["file"]

                meta, _pts, _g, _b = export_glb_to_obj_dir(rev_glb, td_p / "exp", prefix="p_")
                self.assertIn("texture", meta["p_red_cube"])
                self.assertIn("normal_tex", meta["p_red_cube"])
                self.assertTrue(Path(meta["p_red_cube"]["texture"]).is_file())
                self.assertTrue(Path(meta["p_red_cube"]["normal_tex"]).is_file())

                photo = execute_scene(
                    root,
                    "render_photo",
                    {"size": "320x240", "spp": 8},
                    engine=engine,
                )
                with Image.open(photo["file"]) as im:
                    pixels = list(im.convert("RGB").get_flattened_data())
                red_dominant = sum(1 for r, g, b in pixels if r > 120 and r - g > 60 and r - b > 60)
                self.assertGreater(
                    red_dominant,
                    500,
                    f"Expected strongly red textured pixels in render_photo output, found {red_dominant}",
                )
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
