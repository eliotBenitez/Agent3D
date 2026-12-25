import io
import json
import unittest
from collections import Counter

from PIL import Image

from agent3d import DEMOS, sha
from agent3d.glb_tools import extract_mesh_zup, read_glb
from agent3d.solid import compile_doc
from examples.lodge import SURFACES, lodge_scene


@unittest.skipUnless(
    (DEMOS / "lodge" / "assembly-001.glb").is_file(),
    "Lodge GLB binaries not present (rebuild via examples/lodge.py --fetch)",
)
class LodgeTests(unittest.TestCase):
    root = DEMOS / "lodge"

    @classmethod
    def setUpClass(cls):
        cls.first, cls.optics, cls.lit, cls.latest = json.loads(
            (cls.root / "assembly.json").read_text()
        )[:4]

    def test_editable_assets_are_complete(self):
        spec = self.first["spec"]
        self.assertEqual(spec["scene"], self.optics["spec"]["scene"])
        self.assertEqual(self.latest["spec"]["scene"], lodge_scene())
        self.assertEqual(set(compile_doc(spec)), set(self.first["geometry"]))
        for asset in spec["imports"].values():
            self.assertEqual(sha(self.root / asset["file"]), asset["sha256"])
        self.assertEqual(sha(self.root / self.first["file"]), self.first["sha256"])

    def test_comparison_revisions_share_closed_glazing_and_camera(self):
        self.assertEqual(self.optics["sha256"], self.lit["sha256"])
        self.assertEqual(self.optics["sha256"], self.latest["sha256"])
        self.assertEqual(
            self.first["spec"]["scene"]["camera"], self.latest["spec"]["scene"]["camera"]
        )
        for revision in (self.optics, self.lit, self.latest):
            self.assertEqual(sha(self.root / revision["file"]), revision["sha256"])
            asset = revision["spec"]["imports"]["glass"]
            self.assertEqual(sha(self.root / asset["file"]), asset["sha256"])
        model, raw = read_glb(self.root / self.latest["file"])
        index = next(i for i, n in enumerate(model["nodes"]) if n["name"] == "p_glass")
        glass = extract_mesh_zup(model, raw, index)
        vertices = glass["verts"]
        # UV seams duplicate positions. Each undirected edge needs two
        # oppositely wound faces for unambiguous entry and exit.
        edges = Counter(
            (vertices[f[i - 1]], vertices[f[i]]) for f in glass["faces"] for i in range(3)
        )
        self.assertTrue(edges)
        self.assertTrue(all(edges[a, b] == edges[b, a] == 1 for a, b in edges))

    def test_embedded_maps_match_imported_materials(self):
        model, data = read_glb(self.root / self.first["file"])

        def extract(gltf, raw, slot):
            source = gltf["textures"][slot["index"]]["source"]
            view = gltf["bufferViews"][gltf["images"][source]["bufferView"]]
            start = view.get("byteOffset", 0)
            return raw[start : start + view["byteLength"]]

        for name in SURFACES:
            with self.subTest(name=name):
                asset = self.first["spec"]["imports"][name]
                original, raw = read_glb(self.root / asset["file"])
                mesh = next(m for m in model["meshes"] if m["name"] == "p_" + name)
                primitive = mesh["primitives"][0]
                self.assertIn("TEXCOORD_0", primitive["attributes"])
                mat = model["materials"][primitive["material"]]
                self.assertEqual(mat["name"], "m_" + name)
                before = original["materials"][0]
                pbr = mat["pbrMetallicRoughness"]
                for key in [
                    "normalTexture",
                    "baseColorTexture",
                    "metallicRoughnessTexture",
                    "occlusionTexture",
                ]:
                    if name in ("needles", "ferns") and key in (
                        "metallicRoughnessTexture",
                        "occlusionTexture",
                    ):
                        continue
                    texture = extract(model, data, mat.get(key) or pbr[key])
                    expected = extract(
                        original, raw, before.get(key) or before["pbrMetallicRoughness"][key]
                    )
                    self.assertTrue(texture == expected, key)
                    with Image.open(io.BytesIO(texture)) as bitmap:
                        self.assertGreaterEqual(min(bitmap.size), 1024)
                        if name in ("needles", "ferns") and key == "baseColorTexture":
                            self.assertEqual(mat["alphaMode"], "MASK")
                            self.assertEqual(bitmap.mode, "RGBA")
                        bitmap.verify()
