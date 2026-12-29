"""Resident CPU and Vulkan renderers, scene-linear AOVs, picking and image diagnostics."""

import io
import json
import struct
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path

import mmh3
import numpy as np
import OpenEXR
from PIL import Image

from agent3d.desk import require
from agent3d.native_photo import _agx_config, _executable, _write_scene, advanced_material, gpu_metadata
from agent3d.solid import make_resolvers
from agent3d.spatial import camera_basis, resolve_id

RGB = (
    "raw",
    "direct",
    "indirect",
    "diffuse",
    "specular",
    "transmission",
    "emission",
    "volume",
    "sky",
    "position",
    "normal",
    "albedo",
)
SCALAR = ("depth", "primitive", "face", "variance")


def packed_material(mat):
    p = mat.get("pbrMetallicRoughness", {})
    ext = mat.get("extensions", {})
    emission = np.array(mat.get("emissiveFactor", [0] * 3)) * ext.get(
        "KHR_materials_emissive_strength", {}
    ).get("emissiveStrength", 1)
    return struct.pack(
        "<20f",
        *p.get("baseColorFactor", [1] * 4),
        p.get("roughnessFactor", 1),
        p.get("metallicFactor", 1),
        ext.get("KHR_materials_ior", {}).get("ior", 1.5),
        ext.get("KHR_materials_transmission", {}).get("transmissionFactor", 0),
        *emission,
        *advanced_material(mat),
    )


class Worker:
    def __init__(self, session, doc, cam, vulkan=False):
        render = doc["scene"].get("render", {})
        config = _agx_config(render)
        args = [str(_executable(ocio=bool(config), vulkan=vulkan)), "0", "0", "0"]
        if config:
            contrast = render["look"].partition(" - ")[2].strip().title()
            args.extend([str(config), f"AgX - {contrast}"])
        self.transforms = [np.eye(4) for _ in session.parts]
        self.materials = list(map(packed_material, session.initial_mats))
        self.log_offset = 0
        self.metadata = {}
        self.log = tempfile.TemporaryFile(buffering=0)  # noqa: SIM115 - closed with the resident process
        with tempfile.TemporaryFile() as packed:
            _write_scene(packed, session.path, doc, cam)
            packed.seek(0)
            self.process = subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log
            )
            try:
                while data := packed.read(1024 * 1024):
                    self.process.stdin.write(data)
            except BrokenPipeError:
                self.failed()

    def failed(self):
        self.close_process()
        self.log.seek(0)
        error = self.log.read().decode(errors="replace")
        self.log.close()
        raise RuntimeError(error[-1200:] or "Photo worker exited")

    def close_process(self):
        proc = self.process
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        proc.stdout.close()
        try:
            proc.wait(3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def close(self):
        self.close_process()
        self.log.close()

    def draw(self, parts, doc, camera, size, spp, crop, passes):
        data = io.BytesIO()
        data.write(struct.pack("<8i", *size, spp, *crop, int(passes)))
        _write_scene(data, None, doc, camera, header_only=True)
        updates = []
        for i, p in enumerate(parts):
            material = packed_material(p.mat)
            moved = not np.array_equal(p.transform, self.transforms[i])
            changed = self.materials[i] != material
            if not (moved or changed):
                continue
            command = struct.pack("<II", i, int(moved) + 2 * int(changed))
            if moved:
                delta = p.transform @ np.linalg.inv(self.transforms[i])
                command += delta.T.astype("<f4").tobytes()
                self.transforms[i] = p.transform.copy()
            if changed:
                command += material
                self.materials[i] = material
            updates.append(command)
        data.write(struct.pack("<I", len(updates)))
        data.writelines(updates)
        w, h = crop[2:]
        try:
            self.process.stdin.write(data.getvalue())
            self.process.stdin.flush()
            pixels = self.process.stdout.read(w * h * 3)
            aux = self.process.stdout.read(w * h * 160) if passes else None
        except BrokenPipeError:
            self.failed()
        if len(pixels) != w * h * 3 or (passes and len(aux) != w * h * 160):
            self.failed()
        frames = {"beauty": np.frombuffer(pixels, np.uint8).reshape(h, w, 3)}
        if passes:
            values = np.frombuffer(aux, "<f4").reshape(h, w, 40)
            frames.update({key: values[:, :, 3 * i : 3 * i + 3] for i, key in enumerate(RGB)})
            frames.update({key: values[:, :, 36 + i] for i, key in enumerate(SCALAR)})
        return frames, len(updates)


class VulkanWorker(Worker):
    """Fixed viewport GPU preview. One material slot per primitive allows independent edits."""

    def __init__(self, session, doc, cam, size):
        from agent3d.gpu_photo import (
            _AGX_LOOKS,
            _TONEMAP_IDS,
            _gpu_artifacts,
            _hex_linear,
        )

        spv, binary = _gpu_artifacts()
        self.size = tuple(size)
        scene = doc["scene"]
        render = scene.get("render", {})
        world = scene.get("world", {})
        self.light_count = len(scene.get("lights", []))
        parts = session.parts
        self.transforms = [p.transform.copy() for p in parts]
        self.materials = [packed_material(p.mat) for p in parts]
        self.log = tempfile.TemporaryFile()  # noqa: SIM115 - closed with the resident process
        self.process = subprocess.Popen(
            [str(binary), str(spv), *map(str, size), "0"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
        )
        header = struct.pack(
            "<4sI8fif4f3I",
            b"A3DG",
            1,
            *cam["at"],
            *cam["look"],
            cam.get("fov", 36),
            render.get("exposure", 0),
            _TONEMAP_IDS.get(render.get("tonemap"), 0),
            _AGX_LOOKS.get(render.get("look", "").lower(), 1),
            *_hex_linear(world.get("color", "#d8e2ee")),
            world.get("strength", 0.5),
            len(parts),
            self.light_count,
            sum(len(p.mesh.faces) for p in parts),
        )
        stream = self.process.stdin
        try:
            stream.write(header)
            for raw in self.materials:
                v = struct.unpack("<11f", raw)
                stream.write(struct.pack("<10f", *v[:3], v[4], v[5], v[7], v[6], *v[8:]))
            stream.write(bytes(36 * self.light_count))
            for i, p in enumerate(parts):
                mesh = p.mesh
                normals = mesh.vertex_normals
                for start in range(0, len(mesh.faces), 65536):
                    faces = mesh.faces[start : start + 65536]
                    triangles = np.empty((len(faces), 19), "<f4")
                    triangles[:, :9] = mesh.vertices[faces].reshape(-1, 9)
                    triangles[:, 9:18] = normals[faces].reshape(-1, 9)
                    triangles.view("<u4")[:, 18] = i
                    stream.write(triangles.tobytes())
        except BrokenPipeError:
            self.failed()

    def draw(self, parts, doc, camera, size, spp, crop, passes):
        from agent3d.gpu_photo import _hex_linear

        scene = doc["scene"]
        exposure = scene.get("render", {}).get("exposure", 0) + camera.get("exposure_bias", 0)
        data = io.BytesIO()
        data.write(
            struct.pack(
                "<I8f", spp, *camera["at"], *camera["look"], camera.get("fov", 36), exposure
            )
        )
        for lamp in scene.get("lights", []):
            kind = {"point": 0, "sun": 1, "area": 2}[lamp["kind"]]
            data.write(
                struct.pack(
                    "<12f",
                    *lamp.get("at", lamp.get("dir")),
                    kind,
                    *_hex_linear(lamp.get("color", "#ffffff")),
                    lamp.get("power", 100),
                    lamp.get("size", 0),
                    0,
                    0,
                    0,
                )
            )
        moved = {}
        materials = {}
        for i, p in enumerate(parts):
            raw = packed_material(p.mat)
            if raw != self.materials[i]:
                v = struct.unpack("<11f", raw)
                materials[i] = struct.pack("<I12f", i, *v[:3], v[4], *v[8:], v[5], v[7], v[6], 0, 0)
                self.materials[i] = raw
            if not np.array_equal(p.transform, self.transforms[i]):
                delta = p.transform @ np.linalg.inv(self.transforms[i])
                rotation = delta[:3, :3]
                moved[i] = struct.pack(
                    "<I21f", i, *rotation.ravel(), *delta[:3, 3], *np.linalg.inv(rotation).T.ravel()
                )
                self.transforms[i] = p.transform.copy()
        for edits in (materials, moved):
            data.write(struct.pack("<I", len(edits)))
            data.writelines(edits.values())
        w, h = size
        try:
            self.process.stdin.write(data.getvalue())
            self.process.stdin.flush()
            frame = self.process.stdout.read(w * h * 3)
        except BrokenPipeError:
            self.failed()
        if len(frame) != w * h * 3:
            self.failed()
        return {"beauty": np.frombuffer(frame, np.uint8).reshape(h, w, 3)}, len(
            set(materials) | set(moved)
        )


def crypto(names, ids, layer, header, channels):
    # Cryptomatte uint32_to_float32 with one full-coverage pinhole sample.
    manifest = {}
    table = [0]
    for name in names:
        code = mmh3.hash(name, signed=False)
        manifest[name] = f"{code:08x}"
        if (code >> 23) & 255 in (0, 255):
            code ^= 1 << 23
        table.append(code)
    prefix = f"cryptomatte/{mmh3.hash(layer, signed=False):08x}"[:-1] + "/"
    header.update(
        {
            prefix + "name": layer,
            prefix + "hash": "MurmurHash3_32",
            prefix + "conversion": "uint32_to_float32",
            prefix + "manifest": json.dumps(manifest),
        }
    )
    values = np.asarray(table, np.uint32).view(np.float32)[ids]
    channels[layer + "00.R"] = values
    channels[layer + "00.G"] = (ids > 0).astype(np.float32)
    for k in ("B", "A"):
        channels[layer + "00." + k] = np.zeros_like(values)


def write_exr(path, frames, objects, materials):
    header = {}
    channels = {}
    for key, value in frames.items():
        if key == "beauty":
            continue
        if key == "raw":
            for i, k in enumerate("RGB"):
                channels[k] = value[:, :, i]
        elif value.ndim == 2:
            channels[key] = value
        else:
            for i, k in enumerate("XYZ" if key in ("position", "normal", "motion") else "RGB"):
                if i < value.shape[2]:
                    channels[key + "." + k] = value[:, :, i]
    crypto(objects, frames["object_id"], "CryptoObject", header, channels)
    crypto(materials, frames["material_id"], "CryptoMaterial", header, channels)
    OpenEXR.File(
        header, {k: np.ascontiguousarray(v, np.float32) for k, v in channels.items()}
    ).write(str(path))


def preview_image(name, value):
    if name == "beauty":
        return Image.fromarray(value)
    if name == "normal":
        color = value * 0.5 + 0.5
    elif name in ("object_id", "material_id", "primitive", "face"):
        ids = value.astype(np.uint32)
        color = ((ids[..., None] * np.array([113, 151, 179])) % 255) / 255.0
    elif name in ("motion", "position"):
        color = np.zeros((*value.shape[:2], 3))
        color[:, :, : value.shape[2]] = 0.5 + 0.5 * value / max(float(np.abs(value).max()), 1e-8)
    elif value.ndim == 2:
        color = value / max(float(np.percentile(value, 99)), 1e-8)
    else:
        color = np.maximum(value, 0) ** (1 / 2.2)
    return Image.fromarray(np.uint8(np.clip(color, 0, 1) * 255 + 0.5))


def report(frames):
    rgb = frames["beauty"]
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722])
    info = {
        "mean_luma": float(luma.mean()),
        "clipped": float((rgb.max(axis=2) >= 254).mean()),
        "dark": float((luma < 5).mean()),
    }
    if "variance" in frames:
        info.update(
            mean_variance=float(frames["variance"].mean()),
            foreground=float((frames["depth"] > 0).mean()),
        )
    return info


class Diagnostics:
    def _camera(self, override=None):
        cam = override or self.doc.get("scene", {}).get("camera")
        if cam:
            cam = deepcopy(cam)
            num, vec = make_resolvers(self.doc.get("params", {}))
            for key in ("at", "look"):
                cam[key] = vec(cam[key], 3)
            for key in ("fov", "focus", "aperture", "exposure_bias"):
                if key in cam:
                    cam[key] = num(cam[key])
            return cam
        bounds = np.array([p.mesh.bounds for p in self.parts])
        a, b = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
        target = (a + b) / 2
        eye = target + np.array([0.8, -1.5, 0.9]) * max(0.1, np.linalg.norm(b - a))
        return {"at": eye.tolist(), "look": target.tolist(), "fov": 42}

    def pick(self, x, y, size=(640, 400), camera=None):
        w, h = size
        require(0 <= x < w and 0 <= y < h, "Pixel outside frame")
        eye, basis, scale = camera_basis(self._camera(camera))
        return self.raycast(
            eye, [(x + 0.5 - w / 2) * scale / h, (h / 2 - y - 0.5) * scale / h, 1] @ basis
        )

    def check_visibility(self, name, size=(160, 100), camera=None):
        w, h = size
        require(0 < w and 0 < h and w * h <= 1000000, "Visibility grid too large")
        idx = self._indices(name)
        eye, basis, scale = camera_basis(self._camera(camera))
        y, x = np.indices((h, w))
        d = (
            np.stack(
                [(x + 0.5 - w / 2) * scale / h, (h / 2 - y - 0.5) * scale / h, np.ones_like(x)],
                axis=-1,
            ).reshape(-1, 3)
            @ basis
        )
        d /= np.linalg.norm(d, axis=1)[:, None]
        o = np.broadcast_to(eye, d.shape).copy()
        alone = self.cast(o, d, only=name)[0] >= 0
        total = int(alone.sum())
        ids = self.cast(o[alone], d[alone])[0] if total else np.array([], int)
        visible = int(np.isin(ids, idx).sum())
        return {
            "projected_pixels": total,
            "visible_pixels": visible,
            "fraction": visible / max(1, total),
            "occluders": sorted({self.parts[i].name for i in ids if i >= 0 and i not in idx}),
        }

    def _motion(self, frames, cam, size, crop):
        pos = frames["position"]
        motion = np.zeros((*pos.shape[:2], 2), np.float32)
        if self._previous:
            oldcam, transforms = self._previous
            eye, basis, scale = camera_basis(oldcam)
            for i, p in enumerate(self.parts):
                mask = frames["primitive"] == i + 1
                if not mask.any():
                    continue
                delta = transforms[i] @ np.linalg.inv(p.transform)
                v = (pos[mask] @ delta[:3, :3].T + delta[:3, 3] - eye) @ basis.T
                y, x = np.nonzero(mask)
                denom = np.maximum(v[:, 2], 1e-6) * scale / size[1]
                motion[mask] = np.stack(
                    [
                        x + crop[0] + 0.5 - size[0] / 2 - v[:, 0] / denom,
                        y + crop[1] + 0.5 - size[1] / 2 + v[:, 1] / denom,
                    ],
                    axis=1,
                )
        self._previous = (cam, [p.transform.copy() for p in self.parts])
        return motion

    def preview(
        self,
        size=(640, 400),
        spp=4,
        camera=None,
        region=None,
        passes=False,
        exr=False,
        backend="cpu",
    ):
        self._check()
        if isinstance(size, str):
            size = tuple(map(int, size.split("x")))
        w, h = size
        crop = region or (0, 0, w, h)
        x, y, cw, ch = crop
        require(
            all(type(i) is int for i in (*size, *crop, spp))
            and min(x, y) >= 0
            and min(cw, ch) > 0
            and x + cw <= w <= 16384
            and y + ch <= h <= 16384
            and 1 <= spp <= 256
            and cw * ch <= 8500000,
            "Invalid image dimensions, region or spp",
        )
        doc = deepcopy(self.doc)
        scene = doc.setdefault("scene", {})
        if not scene.get("world") and not scene.get("lights"):
            scene["world"] = {"strength": 0.7, "top": "#ffffff", "bottom": "#475462"}
        cam = self._camera(camera)
        scene["camera"] = cam
        diagnostics = bool(passes or exr)
        require(backend in ("cpu", "gpu", "gpu_fast"), "Expected cpu, gpu or gpu_fast backend")
        if (
            self.gpu
            and isinstance(self.gpu, VulkanWorker) != (backend == "gpu_fast")
            and backend != "cpu"
        ):
            self.gpu.close()
            self.gpu = None
        if backend == "gpu":
            reused = bool(self.gpu)
            if not self.gpu:
                self.gpu = Worker(self, doc, cam, vulkan=True)
            worker = self.gpu
        elif backend == "gpu_fast":
            require(not diagnostics and region is None, "Use the CPU backend for passes and crops")
            if self.gpu and (
                self.gpu.size != tuple(size) or self.gpu.light_count != len(scene.get("lights", []))
            ):
                self.gpu.close()
                self.gpu = None
            reused = bool(self.gpu)
            if not self.gpu:
                self.gpu = VulkanWorker(self, doc, cam, size)
            worker = self.gpu
        else:
            reused = bool(self.worker)
            if not self.worker:
                self.worker = Worker(self, doc, cam)
            worker = self.worker
        try:
            frames, updated = worker.draw(self.parts, doc, cam, size, spp, crop, diagnostics)
        except BaseException:
            self._stop()
            raise
        objects = list(self.groups)
        mats = [p.mat.get("name", f"material_{i}") for i, p in enumerate(self.parts)]
        materials = list(dict.fromkeys(mats))
        if diagnostics:
            ids = frames["primitive"].astype(int)
            frames["object_id"] = np.array(
                [0] + [objects.index(p.name) + 1 for p in self.parts], np.uint32
            )[ids]
            frames["material_id"] = np.array(
                [0] + [materials.index(m) + 1 for m in mats], np.uint32
            )[ids]
            frames["motion"] = self._motion(frames, cam, size, crop)
        folder = Path(tempfile.mkdtemp(prefix=f"frame-{self.base}-", dir=self.root))
        keys = (
            list(frames)
            if passes is True
            else ["beauty", *([passes] if isinstance(passes, str) else passes or [])]
        )
        files = {}
        for key in dict.fromkeys(keys):
            require(key in frames, f"Unknown pass {key}")
            dest = folder / (key + ".png")
            preview_image(key, frames[key]).save(dest)
            files[key] = str(dest)
        if exr:
            write_exr(folder / "layers.exr", frames, objects, materials)
            files["exr"] = str(folder / "layers.exr")
        result = {
            "file": files["beauty"],
            "files": files,
            "revision": self.base,
            "generation": self.generation,
            "size": [cw, ch],
            "full_size": list(size),
            "region": list(crop),
            "spp": spp,
            "camera": cam,
            "objects": objects,
            "materials": materials,
            "metrics": report(frames),
            "renderer_pid": worker.process.pid,
            "backend": backend,
            "reused": reused,
            "updated_primitives": updated,
        }
        if backend == "gpu":
            # The worker is waiting for its next request. Read only new log records
            # and retain device and traversal details reported once at startup.
            worker.log.seek(worker.log_offset)
            worker.metadata.update(gpu_metadata(worker.log.read()))
            worker.log_offset = worker.log.tell()
            result.update(worker.metadata)
        (folder / "frame.json").write_text(json.dumps(result, indent=2))
        self.last_frame = frames, folder, result
        return result

    def mask(self, name):
        require(self.last_frame and "object_id" in self.last_frame[0], "Render with passes first")
        frames, folder, result = self.last_frame
        self._indices(name)
        n = result["objects"].index(resolve_id(name)) + 1
        mask = frames["object_id"] == n
        dest = folder / f"mask-{n}.png"
        Image.fromarray(mask).save(dest)
        return {"file": str(dest), "pixels": int(mask.sum())}

    def compare_backends(self, size=(640, 400), spp=4, camera=None, region=None):
        """Compare two complete previews with the same crop, seed and camera."""
        from time import perf_counter

        result = {}
        frames = []
        for backend in ("cpu", "gpu"):
            start = perf_counter()
            frame = self.preview(
                size=size, spp=spp, camera=camera, region=region, passes=True, backend=backend
            )
            result[backend] = {
                "seconds": perf_counter() - start,
                "file": frame["file"],
                "reused": frame["reused"],
            }
            frames.append({k: self.last_frame[0][k] for k in ("beauty", "raw", "object_id")})
        for key in frames[0]:
            diff = abs(frames[0][key].astype(np.float32) - frames[1][key])
            if key == "object_id":
                result["id_mismatch_fraction"] = float(np.mean(diff != 0))
                continue
            result[key] = {"mae": float(diff.mean()), "p99": float(np.percentile(diff, 99))}
            if key == "beauty":
                path = self.last_frame[1] / "backend_difference.png"
                Image.fromarray(np.minimum(255, diff * 8).astype(np.uint8)).save(path)
                result["difference_x8"] = str(path)
        return result

    def compare(self, reference):
        require(self.last_frame, "Render a frame first")
        frames, folder, result = self.last_frame
        with Image.open(reference) as image:
            ref = np.asarray(
                image.convert("RGB").resize(tuple(result["full_size"]), Image.Resampling.LANCZOS)
            )
        x, y, w, h = result["region"]
        diff = np.abs(frames["beauty"].astype(np.float32) - ref[y : y + h, x : x + w])
        path = folder / "difference.png"
        Image.fromarray(np.uint8(np.minimum(diff * 4, 255))).save(path)
        scores = {}
        if "object_id" in frames:
            for i, name in enumerate(result["objects"], 1):
                mask = frames["object_id"] == i
                if mask.any():
                    scores[name] = float(diff[mask].mean())
        # Report the largest local discrepancies in full-frame coordinates.
        tiles = []
        for j in range(0, h, 64):
            for i in range(0, w, 64):
                tile = diff[j : j + 64, i : i + 64]
                tiles.append(
                    {
                        "region": [x + i, y + j, tile.shape[1], tile.shape[0]],
                        "mae": float(tile.mean()),
                    }
                )
        tiles.sort(key=lambda t: t["mae"], reverse=True)
        return {
            "mae": float(diff.mean()),
            "objects": scores,
            "regions": tiles[:8],
            "file": str(path),
        }

    def inspect(
        self,
        geometry=True,
        lighting=True,
        materials=True,
        physics=False,
        composition=True,
        deep=False,
    ):
        self._check()
        result = self.status()
        if geometry:
            result["open"] = [p.name for p in self.parts if not p.solid.is_watertight]
            result["degenerate_faces"] = {
                p.name: int((p.mesh.area_faces < 1e-12).sum())
                for p in self.parts
                if p.mesh.area_faces.min() < 1e-12
            }
            result["inconsistent_winding"] = [
                p.name for p in self.parts if not p.solid.is_winding_consistent
            ]
            result["inverted"] = [
                p.name for p in self.parts if p.solid.is_watertight and p.solid.volume < 0
            ]
            if deep:
                result["self_intersections"] = {n: self.self_intersections(n) for n in self.groups}
        if physics:
            result["contacts"] = self.collisions()
            result["unsupported"] = [
                k for k in self.groups if not self.check_support(k)["supported"]
            ]
        if materials:
            result["materials"] = {p.name: p.material_info(deep=deep) for p in self.parts}
        if lighting or composition:
            if not self.last_frame or "object_id" not in self.last_frame[0]:
                self.preview(passes=True)
            frames, _, info = self.last_frame
            if lighting:
                result["lighting"] = info["metrics"]
            if composition:
                ids = frames["object_id"]
                result["coverage"] = {
                    n: float((ids == i).mean()) for i, n in enumerate(info["objects"], 1)
                }
                borders = np.concatenate([ids[0], ids[-1], ids[:, 0], ids[:, -1]])
                result["touching_border"] = [
                    info["objects"][i - 1] for i in np.unique(borders) if i
                ]
        return result

    def suggest_camera(self, name, size=(96, 64), fov=40):
        """Rank a ring of perspective cameras by projected and visible area."""
        b = self._bounds(name)
        center = b.mean(axis=0)
        require(10 <= fov <= 120, "Invalid field of view")
        distance = 0.62 * np.linalg.norm(b[1] - b[0]) / np.sin(np.deg2rad(fov) / 2)
        candidates = []
        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            direction = np.array([np.sin(angle), -np.cos(angle), 0.45])
            camera = {
                "at": (center + direction * distance).tolist(),
                "look": center.tolist(),
                "fov": fov,
            }
            visibility = self.check_visibility(name, size, camera)
            score = visibility["fraction"] * visibility["visible_pixels"]
            candidates.append(dict(camera=camera, score=score, **visibility))
        return max(candidates, key=lambda item: item["score"])

    def pixel(self, x, y):
        require(self.last_frame is not None, "Render a frame first")
        frames, _, info = self.last_frame
        w, h = info["size"]
        require(
            type(x) is int and type(y) is int and 0 <= x < w and 0 <= y < h,
            "Pixel outside rendered region",
        )
        result = {key: value[y, x].tolist() for key, value in frames.items()}
        if "primitive" in result:
            for field in ("primitive", "face"):
                result[field] = int(result[field]) - 1
        for key in ("object", "material"):
            index = result.get(key + "_id")
            if index:
                result[key] = info[key + "s"][index - 1]
        return result

    def dashboard(self):
        """Write a portable inspector alongside the PNGs, without a web server."""
        import base64

        require(self.last_frame and "object_id" in self.last_frame[0], "Render with passes first")
        frames, folder, result = self.last_frame
        keys = [key for key in result["files"] if key != "exr"]
        if (folder / "difference.png").exists():
            keys.append("difference")
        data = {
            key: result[key]
            for key in ("objects", "materials", "size", "metrics", "spp", "revision")
        }
        data["layers"] = keys
        for key, dtype in (("object_id", "<u2"), ("material_id", "<u2"), ("depth", "<f4")):
            data[key] = base64.b64encode(frames[key].astype(dtype).tobytes()).decode("ascii")
        template = Path(__file__).with_name("inspector.html").read_text(encoding="utf-8")
        path = folder / "index.html"
        path.write_text(
            template.replace("/*FRAME*/", json.dumps(data).replace("<", "\\u003c")),
            encoding="utf-8",
        )
        return {"file": str(path)}
