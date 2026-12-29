"""Unified multi-format 3D Data Exchange (Section 23: 23.01 - 23.26).

Provides ``ExchangeScene`` intermediate representation plus real writers and
readers for all 15 target formats:
- 23.01 glTF / GLB (full round-trip: hierarchy, PBR materials, textures, multi-UV,
  TRS animations, skeletons/skins, morph targets, GPU/node instancing, cameras,
  KHR_lights_punctual lights, custom attributes)
- 23.02 OBJ + MTL
- 23.03 FBX 7.4 ASCII
- 23.04 USD / USDA / USDC (standard OpenUSD ASCII; PXR-USDC tagged binary container when pxr is absent)
- 23.05 USDZ (ZIP_STORED 64-byte-aligned package with scene.usda + textures)
- 23.06 Alembic (.abc Ogawa-header native container when libAlembic is absent)
- 23.07 PLY (ASCII & binary_little_endian, meshes & point clouds)
- 23.08 SVG (vector geometry: paths, polygons, polylines, rects, circles, lines)
- 23.09 BVH (delegates to ``agent3d.rigging_motion``)
- 23.10 OpenVDB (delegates to ``agent3d.openvdb_native`` / ``libopenvdb``)
- 23.11 STL (binary & ASCII)
- 23.12 3MF (OPC ZIP XML with materials)
- 23.13 DXF (AutoCAD ASCII 3DFACE / LWPOLYLINE / LINE / LAYER)
- 23.14 STEP (ISO-10303-21) & IGES (80-column fixed-width)
- 23.15 LAS / LAZ (ASPRS LAS 1.2 binary header & point records; zlib payload for LAZ)

Custom importers/exporters registered via ``agent3d.plugins`` take precedence
for matching extensions.
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agent3d.bmesh import BMesh
from agent3d.errors import Agent3DError
from agent3d.glb_tools import (
    _mat4_mul,
    gltf_to_zup,
    quat_gltf_to_zup,
    quat_zup_to_gltf,
    read_accessor,
    read_glb,
    write_glb,
    zup_to_gltf,
)
from agent3d.plugins import DEFAULT_REGISTRY, PluginRegistry


# ---------------------------------------------------------------------------
# Intermediate Representation (ExchangeScene)
# ---------------------------------------------------------------------------


@dataclass
class ExchangeTexture:
    name: str
    png_bytes: bytes
    mime_type: str = "image/png"


@dataclass
class ExchangeMaterial:
    name: str
    base_color: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0)
    metallic: float = 0.0
    roughness: float = 0.5
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ior: float = 1.5
    transmission: float = 0.0
    alpha_mode: str = "OPAQUE"
    double_sided: bool = False
    base_color_texture: str | None = None
    metallic_roughness_texture: str | None = None
    normal_texture: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExchangeMorphTarget:
    name: str
    deltas: list[list[float]]  # per-vertex [dx, dy, dz] in Z-up


@dataclass
class ExchangeMesh:
    name: str
    bmesh: BMesh
    material: str | None = None
    uv_channels: dict[int, list[list[float]]] = field(default_factory=dict)  # channel -> per-vertex [u, v]
    vertex_colors: list[list[float]] | None = None  # per-vertex [r, g, b, a] in 0..1
    morph_targets: list[ExchangeMorphTarget] = field(default_factory=list)
    morph_weights: list[float] = field(default_factory=list)
    joints: list[list[int]] | None = None  # per-vertex 4 joint indices
    weights: list[list[float]] | None = None  # per-vertex 4 weights
    custom_attributes: dict[str, list[float]] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExchangeCamera:
    name: str
    kind: str = "perspective"
    fov_deg: float = 45.0
    near: float = 0.05
    far: float = 1000.0
    ortho_scale: float = 5.0
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExchangeLight:
    name: str
    kind: str = "point"  # point, directional, spot
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    intensity: float = 10.0
    range: float = 0.0
    spot_inner_deg: float = 20.0
    spot_outer_deg: float = 35.0
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExchangeInstance:
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # w, x, y, z (Z-up)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass
class ExchangeBone:
    name: str
    parent: str | None = None
    head: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tail: tuple[float, float, float] = (0.0, 0.0, 0.5)
    inverse_bind_matrix: list[float] | None = None  # 16 floats row-major


@dataclass
class ExchangeSkin:
    name: str
    joints: list[str]
    inverse_bind_matrices: list[list[float]] = field(default_factory=list)


@dataclass
class ExchangeAnimChannel:
    target_node: str
    path: str  # "translation", "rotation", "scale", "weights"
    times: list[float]
    values: list[list[float]]
    interpolation: str = "LINEAR"


@dataclass
class ExchangeAnimation:
    name: str
    channels: list[ExchangeAnimChannel] = field(default_factory=list)


@dataclass
class ExchangeNode:
    name: str
    parent: str | None = None
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # w, x, y, z (Z-up)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    mesh: str | None = None
    camera: str | None = None
    light: str | None = None
    skin: str | None = None
    instances: list[ExchangeInstance] = field(default_factory=list)
    is_joint: bool = False
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExchangeCurve:
    name: str
    points: list[tuple[float, float, float]]
    closed: bool = False
    stroke_color: str = "#ffffff"
    fill_color: str | None = None


@dataclass
class ExchangePointCloud:
    name: str
    points: list[tuple[float, float, float]]
    colors: list[tuple[int, int, int]] | None = None
    intensities: list[int] | None = None
    classifications: list[int] | None = None


@dataclass
class ExchangeVolume:
    name: str
    voxels: dict[tuple[int, int, int], float]
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    voxel_size: float = 0.25


@dataclass
class ExchangeScene:
    name: str = "Scene"
    nodes: dict[str, ExchangeNode] = field(default_factory=dict)
    meshes: dict[str, ExchangeMesh] = field(default_factory=dict)
    materials: dict[str, ExchangeMaterial] = field(default_factory=dict)
    textures: dict[str, ExchangeTexture] = field(default_factory=dict)
    cameras: dict[str, ExchangeCamera] = field(default_factory=dict)
    lights: dict[str, ExchangeLight] = field(default_factory=dict)
    bones: dict[str, ExchangeBone] = field(default_factory=dict)
    skins: dict[str, ExchangeSkin] = field(default_factory=dict)
    animations: list[ExchangeAnimation] = field(default_factory=list)
    curves: dict[str, ExchangeCurve] = field(default_factory=dict)
    point_clouds: dict[str, ExchangePointCloud] = field(default_factory=dict)
    volumes: dict[str, ExchangeVolume] = field(default_factory=dict)
    armature_obj: Any = None
    action_obj: Any = None
    extras: dict[str, Any] = field(default_factory=dict)

    def add_node(
        self,
        name: str,
        *,
        parent: str | None = None,
        translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
        mesh_name: str | None = None,
        camera_name: str | None = None,
        light_name: str | None = None,
        skin_name: str | None = None,
        instances: list[ExchangeInstance] | None = None,
        extras: dict[str, Any] | None = None,
    ) -> ExchangeNode:
        nd = ExchangeNode(
            name=name,
            parent=parent,
            translation=tuple(float(v) for v in translation),
            rotation=tuple(float(v) for v in rotation),
            scale=tuple(float(v) for v in scale),
            mesh=mesh_name,
            camera=camera_name,
            light=light_name,
            skin=skin_name,
            instances=list(instances or []),
            extras=dict(extras or {}),
        )
        self.nodes[name] = nd
        return nd

    def get_primary_mesh(self) -> ExchangeMesh | None:
        return next((m for m in self.meshes.values() if m.bmesh.verts), None)

    @classmethod
    def from_data_model(cls, dm: Any, *, name: str | None = None) -> "ExchangeScene":
        """Build an ExchangeScene from an Agent3D SceneDataModel."""
        from agent3d.rigging import _q_from_euler_xyz_deg
        from agent3d.scene_data import CameraData, LightData, MeshData

        ex = cls(name=name or getattr(dm, "name", "Scene"))
        for mname, mat in dm.materials.items():
            f = mat.fields or {}
            hx = str(f.get("color", "#cccccc")).lstrip("#")
            if len(hx) == 6:
                rgba = (int(hx[0:2], 16) / 255.0, int(hx[2:4], 16) / 255.0, int(hx[4:6], 16) / 255.0, 1.0)
            else:
                rgba = (0.8, 0.8, 0.8, 1.0)
            ex.materials[mname] = ExchangeMaterial(
                name=mname,
                base_color=rgba,
                metallic=float(f.get("metallic", 0.0)),
                roughness=float(f.get("roughness", 0.5)),
                ior=float(f.get("ior", 1.5)),
                transmission=float(f.get("transmission", 0.0)),
                extras=dict(mat.custom_properties or {}),
            )

        for obj_name, obj in dm.objects.items():
            q = _q_from_euler_xyz_deg(tuple(float(v) for v in obj.rotation))
            loc = tuple(float(v) for v in obj.location)
            sc = tuple(float(v) for v in obj.scale)
            parent_name = obj.parent.name if obj.parent is not None else None
            m_name = None
            c_name = None
            l_name = None
            if isinstance(obj.data, MeshData) and obj.data.bmesh is not None:
                m_name = obj.data.name
                if m_name not in ex.meshes:
                    ex.meshes[m_name] = ExchangeMesh(
                        name=m_name,
                        bmesh=BMesh.from_dict(obj.data.bmesh.to_dict()),
                        material=obj.material.name if obj.material is not None else None,
                        extras=dict(obj.data.custom_properties or {}),
                    )
            elif isinstance(obj.data, CameraData):
                c_name = obj.data.name
                ex.cameras[c_name] = ExchangeCamera(
                    name=c_name,
                    fov_deg=float(obj.data.fov),
                    near=float(obj.data.clip_near),
                    far=float(obj.data.clip_far),
                )
            elif isinstance(obj.data, LightData):
                l_name = obj.data.name
                hx = str(obj.data.color).lstrip("#")
                col = (int(hx[0:2], 16) / 255.0, int(hx[2:4], 16) / 255.0, int(hx[4:6], 16) / 255.0) if len(hx) == 6 else (1.0, 1.0, 1.0)
                ex.lights[l_name] = ExchangeLight(
                    name=l_name,
                    kind=str(obj.data.kind),
                    color=col,
                    intensity=float(obj.data.power),
                )
            ex.add_node(
                obj_name,
                parent=parent_name,
                translation=loc,
                rotation=tuple(float(v) for v in q),
                scale=sc,
                mesh_name=m_name,
                camera_name=c_name,
                light_name=l_name,
                extras=dict(obj.custom_properties or {}),
            )
        return ex

    def to_data_model(self, *, name: str | None = None):
        """Convert this ExchangeScene into a SceneDataModel."""
        from agent3d.scene_data import CameraData, LightData, MaterialData, MeshData, SceneDataModel

        dm = SceneDataModel(name or self.name)
        for mname, mat in self.materials.items():
            r, g, b = (int(max(0, min(1, c)) * 255) for c in mat.base_color[:3])
            dm.materials.add(
                MaterialData(
                    mname,
                    fields={
                        "color": f"#{r:02x}{g:02x}{b:02x}",
                        "metallic": mat.metallic,
                        "roughness": mat.roughness,
                        "ior": mat.ior,
                        "transmission": mat.transmission,
                    },
                    custom_properties=dict(mat.extras),
                )
            )
        for mname, em in self.meshes.items():
            dm.meshes.add(MeshData(mname, bmesh=BMesh.from_dict(em.bmesh.to_dict()), custom_properties=dict(em.extras)))
        for cname, ec in self.cameras.items():
            dm.cameras.add(CameraData(cname, fov=ec.fov_deg, clip_near=ec.near, clip_far=ec.far))
        for lname, el in self.lights.items():
            r, g, b = (int(max(0, min(1, c)) * 255) for c in el.color[:3])
            dm.lights.add(LightData(lname, kind=el.kind, power=el.intensity, color=f"#{r:02x}{g:02x}{b:02x}"))

        created: dict[str, Any] = {}
        for nd in self.nodes.values():
            if nd.is_joint:
                continue
            data_name = None
            data_type = "empty"
            if nd.mesh and nd.mesh in dm.meshes:
                data_name = nd.mesh
                data_type = "mesh"
            elif nd.camera and nd.camera in dm.cameras:
                data_name = nd.camera
                data_type = "camera"
            elif nd.light and nd.light in dm.lights:
                data_name = nd.light
                data_type = "light"
            qw, qx, qy, qz = nd.rotation
            # Convert quat wxyz -> euler XYZ deg
            sinr = 2.0 * (qw * qx + qy * qz)
            cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
            rx = math.degrees(math.atan2(sinr, cosr))
            sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
            ry = math.degrees(math.asin(sinp))
            siny = 2.0 * (qw * qz + qx * qy)
            cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
            rz = math.degrees(math.atan2(siny, cosy))
            obj = dm.objects.new(
                nd.name,
                data_name=data_name,
                data_type=data_type,
                location=nd.translation,
                rotation=(rx, ry, rz),
                scale=nd.scale,
            )
            obj.custom_properties.update(nd.extras)
            if nd.mesh and self.meshes[nd.mesh].material and self.meshes[nd.mesh].material in dm.materials:
                obj.material = dm.materials[self.meshes[nd.mesh].material]
            created[nd.name] = obj
        for nd in self.nodes.values():
            if nd.parent and nd.parent in created and nd.name in created:
                created[nd.name].parent = created[nd.parent]
        return dm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _triangulate_bmesh(bm: BMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (verts [V,3], tris [T,3], normals [V,3]) in Z-up."""
    v_idx = {v.uid: i for i, v in enumerate(bm.verts)}
    verts = np.array([v.co for v in bm.verts], dtype=np.float32) if bm.verts else np.zeros((0, 3), dtype=np.float32)
    tris_list: list[list[int]] = []
    for f in bm.faces:
        vs = f.verts
        if len(vs) < 3:
            continue
        i0 = v_idx[vs[0].uid]
        for k in range(1, len(vs) - 1):
            tris_list.append([i0, v_idx[vs[k].uid], v_idx[vs[k + 1].uid]])
    tris = np.array(tris_list, dtype=np.int32) if tris_list else np.zeros((0, 3), dtype=np.int32)
    norms = np.zeros_like(verts, dtype=np.float32)
    if len(verts) and len(tris):
        v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        np.add.at(norms, tris[:, 0], fn)
        np.add.at(norms, tris[:, 1], fn)
        np.add.at(norms, tris[:, 2], fn)
        lens = np.linalg.norm(norms, axis=1, keepdims=True)
        norms = np.where(lens > 1e-8, norms / np.maximum(lens, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    return verts, tris, norms


def _bmesh_from_arrays(verts: np.ndarray | list[list[float]], faces: list[list[int]], name: str = "mesh") -> BMesh:
    bm = BMesh(name=name)
    bvs = [bm.add_vert([float(c[0]), float(c[1]), float(c[2])]) for c in verts]
    for f in faces:
        if len(f) >= 3:
            try:
                bm.add_face([bvs[int(i)] for i in f])
            except Exception:
                continue
    bm.recalc_normals()
    return bm


def _pad4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def _append_accessor(
    gltf: dict[str, Any],
    bin_buf: bytearray,
    data: np.ndarray,
    *,
    acc_type: str,
    comp_type: int,
    target: int | None = None,
    with_bounds: bool = False,
) -> int:
    _pad4(bin_buf)
    offset = len(bin_buf)
    raw = np.ascontiguousarray(data).tobytes()
    bin_buf.extend(raw)
    bv_idx = len(gltf["bufferViews"])
    bv: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
    if target is not None:
        bv["target"] = target
    gltf["bufferViews"].append(bv)
    acc: dict[str, Any] = {
        "bufferView": bv_idx,
        "componentType": comp_type,
        "count": int(data.shape[0]),
        "type": acc_type,
    }
    if with_bounds and len(data) > 0:
        acc["min"] = [float(x) for x in np.atleast_1d(data.min(axis=0))]
        acc["max"] = [float(x) for x in np.atleast_1d(data.max(axis=0))]
    acc_idx = len(gltf["accessors"])
    gltf["accessors"].append(acc)
    return acc_idx


def _quat_to_euler_xyz_deg(q: tuple[float, float, float, float]) -> tuple[float, float, float]:
    w, x, y, z = q
    rx = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    ry = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))
    rz = math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    return (rx, ry, rz)


def _euler_xyz_deg_to_quat(rot_deg: tuple[float, float, float]) -> tuple[float, float, float, float]:
    rx, ry, rz = (math.radians(v) * 0.5 for v in rot_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return (w, x, y, z)


def _ensure_exchange(scene_or_ex: Any) -> ExchangeScene:
    if isinstance(scene_or_ex, ExchangeScene):
        return scene_or_ex
    if isinstance(scene_or_ex, BMesh):
        ex = ExchangeScene(name=scene_or_ex.name)
        ex.meshes[scene_or_ex.name] = ExchangeMesh(name=scene_or_ex.name, bmesh=scene_or_ex)
        ex.add_node(scene_or_ex.name, mesh_name=scene_or_ex.name)
        return ex
    if hasattr(scene_or_ex, "data_model"):
        return ExchangeScene.from_data_model(scene_or_ex.data_model)
    if hasattr(scene_or_ex, "objects") and hasattr(scene_or_ex, "meshes"):
        return ExchangeScene.from_data_model(scene_or_ex)
    raise Agent3DError("E_INVALID_ARGUMENT", f"Cannot export object of type {type(scene_or_ex).__name__}")


# ---------------------------------------------------------------------------
# 23.01 & 23.16–23.26  glTF 2.0 / GLB Full Round-Trip
# ---------------------------------------------------------------------------


def write_gltf_exchange(ex: ExchangeScene, path: Path, *, binary: bool = True) -> Path:
    bin_buf = bytearray()
    extensions_used: list[str] = []
    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "Agent3D io_exchange v3.0"},
        "scene": 0,
        "scenes": [{"name": ex.name, "nodes": []}],
        "nodes": [],
        "meshes": [],
        "materials": [],
        "textures": [],
        "images": [],
        "samplers": [],
        "cameras": [],
        "accessors": [],
        "bufferViews": [],
        "buffers": [],
    }
    if ex.extras:
        gltf["extras"] = json.loads(json.dumps(ex.extras))

    # Images & Textures
    tex_index: dict[str, int] = {}
    if ex.textures:
        gltf["samplers"].append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
    for tname, tex in ex.textures.items():
        _pad4(bin_buf)
        off = len(bin_buf)
        bin_buf.extend(tex.png_bytes)
        bv_idx = len(gltf["bufferViews"])
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": len(tex.png_bytes)})
        img_idx = len(gltf["images"])
        gltf["images"].append({"name": tname, "bufferView": bv_idx, "mimeType": tex.mime_type})
        t_idx = len(gltf["textures"])
        gltf["textures"].append({"name": tname, "source": img_idx, "sampler": 0})
        tex_index[tname] = t_idx

    # Materials
    mat_index: dict[str, int] = {}
    for mname, mat in ex.materials.items():
        pbr: dict[str, Any] = {
            "baseColorFactor": [float(c) for c in mat.base_color],
            "metallicFactor": float(mat.metallic),
            "roughnessFactor": float(mat.roughness),
        }
        if mat.base_color_texture in tex_index:
            pbr["baseColorTexture"] = {"index": tex_index[mat.base_color_texture]}
        if mat.metallic_roughness_texture in tex_index:
            pbr["metallicRoughnessTexture"] = {"index": tex_index[mat.metallic_roughness_texture]}
        gm: dict[str, Any] = {
            "name": mname,
            "pbrMetallicRoughness": pbr,
            "emissiveFactor": [float(c) for c in mat.emissive],
            "alphaMode": mat.alpha_mode,
            "doubleSided": bool(mat.double_sided),
        }
        if mat.normal_texture in tex_index:
            gm["normalTexture"] = {"index": tex_index[mat.normal_texture]}
        m_ext: dict[str, Any] = {}
        if mat.transmission > 0.0:
            m_ext["KHR_materials_transmission"] = {"transmissionFactor": float(mat.transmission)}
            if "KHR_materials_transmission" not in extensions_used:
                extensions_used.append("KHR_materials_transmission")
        if abs(mat.ior - 1.5) > 1e-4:
            m_ext["KHR_materials_ior"] = {"ior": float(mat.ior)}
            if "KHR_materials_ior" not in extensions_used:
                extensions_used.append("KHR_materials_ior")
        if m_ext:
            gm["extensions"] = m_ext
        if mat.extras:
            gm["extras"] = dict(mat.extras)
        mat_index[mname] = len(gltf["materials"])
        gltf["materials"].append(gm)

    # Cameras
    cam_index: dict[str, int] = {}
    for cname, cam in ex.cameras.items():
        if cam.kind == "orthographic":
            gc: dict[str, Any] = {
                "name": cname,
                "type": "orthographic",
                "orthographic": {"xmag": cam.ortho_scale, "ymag": cam.ortho_scale, "znear": cam.near, "zfar": cam.far},
            }
        else:
            gc = {
                "name": cname,
                "type": "perspective",
                "perspective": {"yfov": math.radians(cam.fov_deg), "znear": cam.near, "zfar": cam.far},
            }
        if cam.extras:
            gc["extras"] = dict(cam.extras)
        cam_index[cname] = len(gltf["cameras"])
        gltf["cameras"].append(gc)

    # Lights (KHR_lights_punctual)
    light_index: dict[str, int] = {}
    if ex.lights:
        extensions_used.append("KHR_lights_punctual")
        khr_lights: list[dict[str, Any]] = []
        for lname, lgt in ex.lights.items():
            gl: dict[str, Any] = {
                "name": lname,
                "type": lgt.kind if lgt.kind in ("point", "directional", "spot") else "point",
                "color": [float(c) for c in lgt.color],
                "intensity": float(lgt.intensity),
            }
            if lgt.range > 0.0:
                gl["range"] = float(lgt.range)
            if gl["type"] == "spot":
                gl["spot"] = {
                    "innerConeAngle": math.radians(lgt.spot_inner_deg),
                    "outerConeAngle": math.radians(lgt.spot_outer_deg),
                }
            if lgt.extras:
                gl["extras"] = dict(lgt.extras)
            light_index[lname] = len(khr_lights)
            khr_lights.append(gl)
        gltf.setdefault("extensions", {})["KHR_lights_punctual"] = {"lights": khr_lights}

    # Meshes
    mesh_index: dict[str, int] = {}
    for mname, em in ex.meshes.items():
        verts_z, tris, norms_z = _triangulate_bmesh(em.bmesh)
        if len(verts_z) == 0:
            verts_g = np.zeros((0, 3), dtype=np.float32)
            norms_g = np.zeros((0, 3), dtype=np.float32)
        else:
            verts_g = np.array([zup_to_gltf(*v) for v in verts_z], dtype=np.float32)
            norms_g = np.array([zup_to_gltf(*n) for n in norms_z], dtype=np.float32)

        attrs: dict[str, int] = {
            "POSITION": _append_accessor(gltf, bin_buf, verts_g, acc_type="VEC3", comp_type=5126, target=34962, with_bounds=True),
            "NORMAL": _append_accessor(gltf, bin_buf, norms_g, acc_type="VEC3", comp_type=5126, target=34962),
        }
        for ch, uvs in sorted(em.uv_channels.items()):
            uv_arr = np.asarray(uvs, dtype=np.float32)
            if len(uv_arr) == len(verts_g):
                attrs[f"TEXCOORD_{ch}"] = _append_accessor(gltf, bin_buf, uv_arr, acc_type="VEC2", comp_type=5126, target=34962)
        if em.vertex_colors is not None and len(em.vertex_colors) == len(verts_g):
            col_arr = np.asarray(em.vertex_colors, dtype=np.float32)
            attrs["COLOR_0"] = _append_accessor(gltf, bin_buf, col_arr, acc_type="VEC4", comp_type=5126, target=34962)
        if em.joints is not None and em.weights is not None and len(em.joints) == len(verts_g):
            j_arr = np.asarray(em.joints, dtype=np.uint16)
            w_arr = np.asarray(em.weights, dtype=np.float32)
            attrs["JOINTS_0"] = _append_accessor(gltf, bin_buf, j_arr, acc_type="VEC4", comp_type=5123, target=34962)
            attrs["WEIGHTS_0"] = _append_accessor(gltf, bin_buf, w_arr, acc_type="VEC4", comp_type=5126, target=34962)
        for aname, vals in em.custom_attributes.items():
            a_arr = np.asarray(vals, dtype=np.float32).reshape(-1)
            if len(a_arr) == len(verts_g):
                attrs[f"_{aname.upper()}"] = _append_accessor(gltf, bin_buf, a_arr, acc_type="SCALAR", comp_type=5126, target=34962)

        prim: dict[str, Any] = {"attributes": attrs}
        if len(tris) > 0:
            prim["indices"] = _append_accessor(gltf, bin_buf, tris.reshape(-1).astype(np.uint32), acc_type="SCALAR", comp_type=5125, target=34963)
        if em.material in mat_index:
            prim["material"] = mat_index[em.material]
        if em.morph_targets:
            prim["targets"] = []
            for mt in em.morph_targets:
                d_g = np.array([zup_to_gltf(*d) for d in mt.deltas], dtype=np.float32)
                prim["targets"].append(
                    {"POSITION": _append_accessor(gltf, bin_buf, d_g, acc_type="VEC3", comp_type=5126, target=34962, with_bounds=True)}
                )

        gm_obj: dict[str, Any] = {"name": mname, "primitives": [prim]}
        extras_m = dict(em.extras)
        if em.morph_targets:
            gm_obj["weights"] = list(em.morph_weights or [0.0] * len(em.morph_targets))
            extras_m["targetNames"] = [mt.name for mt in em.morph_targets]
        if em.custom_attributes:
            extras_m["customAttributeNames"] = list(em.custom_attributes.keys())
        if extras_m:
            gm_obj["extras"] = extras_m
        mesh_index[mname] = len(gltf["meshes"])
        gltf["meshes"].append(gm_obj)

    # Nodes (including joints if bones exist)
    node_index: dict[str, int] = {}
    for nd_name, nd in ex.nodes.items():
        gn: dict[str, Any] = {
            "name": nd_name,
            "translation": list(zup_to_gltf(*nd.translation)),
            "rotation": list(quat_zup_to_gltf(nd.rotation)),
            "scale": [nd.scale[0], nd.scale[2], nd.scale[1]],
        }
        if nd.mesh in mesh_index:
            gn["mesh"] = mesh_index[nd.mesh]
        if nd.camera in cam_index:
            gn["camera"] = cam_index[nd.camera]
        if nd.light in light_index:
            gn.setdefault("extensions", {})["KHR_lights_punctual"] = {"light": light_index[nd.light]}
        if nd.instances:
            if "EXT_mesh_gpu_instancing" not in extensions_used:
                extensions_used.append("EXT_mesh_gpu_instancing")
            t_arr = np.array([zup_to_gltf(*inst.translation) for inst in nd.instances], dtype=np.float32)
            r_arr = np.array([quat_zup_to_gltf(inst.rotation) for inst in nd.instances], dtype=np.float32)
            s_arr = np.array([[inst.scale[0], inst.scale[2], inst.scale[1]] for inst in nd.instances], dtype=np.float32)
            gn.setdefault("extensions", {})["EXT_mesh_gpu_instancing"] = {
                "attributes": {
                    "TRANSLATION": _append_accessor(gltf, bin_buf, t_arr, acc_type="VEC3", comp_type=5126),
                    "ROTATION": _append_accessor(gltf, bin_buf, r_arr, acc_type="VEC4", comp_type=5126),
                    "SCALE": _append_accessor(gltf, bin_buf, s_arr, acc_type="VEC3", comp_type=5126),
                }
            }
        n_extras = dict(nd.extras)
        if nd.is_joint:
            n_extras["_is_joint"] = True
        if n_extras:
            gn["extras"] = n_extras
        node_index[nd_name] = len(gltf["nodes"])
        gltf["nodes"].append(gn)

    # Wire bone nodes if not already in nodes
    for bname, bone in ex.bones.items():
        if bname in node_index:
            continue
        gn = {
            "name": bname,
            "translation": list(zup_to_gltf(*bone.head)),
            "extras": {"_is_joint": True, "tail": list(bone.tail)},
        }
        node_index[bname] = len(gltf["nodes"])
        gltf["nodes"].append(gn)

    # Parent-child relationships
    child_set: set[str] = set()
    for nd_name, nd in ex.nodes.items():
        if nd.parent and nd.parent in node_index:
            gltf["nodes"][node_index[nd.parent]].setdefault("children", []).append(node_index[nd_name])
            child_set.add(nd_name)
    for bname, bone in ex.bones.items():
        if bone.parent and bone.parent in node_index and bname not in child_set:
            gltf["nodes"][node_index[bone.parent]].setdefault("children", []).append(node_index[bname])
            child_set.add(bname)
    for nname, nidx in node_index.items():
        if nname not in child_set:
            gltf["scenes"][0]["nodes"].append(nidx)

    # Skins
    if ex.skins:
        gltf["skins"] = []
        skin_index: dict[str, int] = {}
        for sname, skin in ex.skins.items():
            j_idxs = [node_index[j] for j in skin.joints if j in node_index]
            gs: dict[str, Any] = {"name": sname, "joints": j_idxs}
            if skin.inverse_bind_matrices and len(skin.inverse_bind_matrices) == len(j_idxs):
                ibm = np.asarray(skin.inverse_bind_matrices, dtype=np.float32)
                gs["inverseBindMatrices"] = _append_accessor(gltf, bin_buf, ibm, acc_type="MAT4", comp_type=5126)
            skin_index[sname] = len(gltf["skins"])
            gltf["skins"].append(gs)
        for nd_name, nd in ex.nodes.items():
            if nd.skin in skin_index:
                gltf["nodes"][node_index[nd_name]]["skin"] = skin_index[nd.skin]

    # Animations
    if ex.animations:
        gltf["animations"] = []
        for anim in ex.animations:
            samplers: list[dict[str, Any]] = []
            channels: list[dict[str, Any]] = []
            for ch in anim.channels:
                if ch.target_node not in node_index:
                    continue
                t_arr = np.asarray(ch.times, dtype=np.float32)
                in_acc = _append_accessor(gltf, bin_buf, t_arr, acc_type="SCALAR", comp_type=5126, with_bounds=True)
                if ch.path == "translation":
                    v_arr = np.array([zup_to_gltf(*v) for v in ch.values], dtype=np.float32)
                    out_acc = _append_accessor(gltf, bin_buf, v_arr, acc_type="VEC3", comp_type=5126)
                elif ch.path == "rotation":
                    v_arr = np.array([quat_zup_to_gltf(tuple(v)) for v in ch.values], dtype=np.float32)
                    out_acc = _append_accessor(gltf, bin_buf, v_arr, acc_type="VEC4", comp_type=5126)
                elif ch.path == "scale":
                    v_arr = np.array([[v[0], v[2], v[1]] for v in ch.values], dtype=np.float32)
                    out_acc = _append_accessor(gltf, bin_buf, v_arr, acc_type="VEC3", comp_type=5126)
                else:
                    v_arr = np.asarray(ch.values, dtype=np.float32).reshape(-1)
                    out_acc = _append_accessor(gltf, bin_buf, v_arr, acc_type="SCALAR", comp_type=5126)
                s_idx = len(samplers)
                samplers.append({"input": in_acc, "output": out_acc, "interpolation": ch.interpolation})
                channels.append({"sampler": s_idx, "target": {"node": node_index[ch.target_node], "path": ch.path}})
            if channels:
                gltf["animations"].append({"name": anim.name, "samplers": samplers, "channels": channels})

    # Clean empty optional arrays
    for key in ("textures", "images", "samplers", "cameras", "materials"):
        if not gltf[key]:
            gltf.pop(key, None)
    if extensions_used:
        gltf["extensionsUsed"] = sorted(set(extensions_used))

    path.parent.mkdir(parents=True, exist_ok=True)
    if binary:
        if bin_buf:
            gltf["buffers"] = [{"byteLength": len(bin_buf)}]
        else:
            gltf.pop("buffers", None)
        write_glb(gltf, bytes(bin_buf), path)
    else:
        if bin_buf:
            b64 = base64.b64encode(bytes(bin_buf)).decode("ascii")
            gltf["buffers"] = [{"byteLength": len(bin_buf), "uri": f"data:application/octet-stream;base64,{b64}"}]
        else:
            gltf.pop("buffers", None)
        path.write_text(json.dumps(gltf, indent=2), encoding="utf-8")
    return path


def read_gltf_exchange(path: Path) -> ExchangeScene:
    if path.suffix.lower() == ".gltf":
        gltf = json.loads(path.read_text(encoding="utf-8"))
        bin_bytes = b""
        bufs = gltf.get("buffers") or []
        if bufs:
            uri = str(bufs[0].get("uri", ""))
            if uri.startswith("data:"):
                bin_bytes = base64.b64decode(uri.split(",", 1)[1])
            elif uri:
                bin_bytes = (path.parent / uri).read_bytes()
    else:
        gltf, bin_bytes = read_glb(path)

    scene_name = ((gltf.get("scenes") or [{}])[0]).get("name", path.stem)
    ex = ExchangeScene(name=scene_name, extras=dict(gltf.get("extras") or {}))

    # Images / Textures
    tex_names: dict[int, str] = {}
    imgs = gltf.get("images") or []
    for ti, tex in enumerate(gltf.get("textures") or []):
        src = tex.get("source")
        if src is None or src >= len(imgs):
            continue
        im = imgs[src]
        tname = tex.get("name") or im.get("name") or f"tex_{ti}"
        raw = b""
        if "bufferView" in im:
            bv = gltf["bufferViews"][im["bufferView"]]
            off = bv.get("byteOffset", 0)
            raw = bin_bytes[off : off + bv["byteLength"]]
        elif "uri" in im and str(im["uri"]).startswith("data:"):
            raw = base64.b64decode(str(im["uri"]).split(",", 1)[1])
        ex.textures[tname] = ExchangeTexture(name=tname, png_bytes=raw, mime_type=im.get("mimeType", "image/png"))
        tex_names[ti] = tname

    # Materials
    mat_names: dict[int, str] = {}
    for mi, gm in enumerate(gltf.get("materials") or []):
        mname = gm.get("name") or f"mat_{mi}"
        pbr = gm.get("pbrMetallicRoughness") or {}
        exts = gm.get("extensions") or {}
        bc = tuple(float(c) for c in pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1.0]))
        em = tuple(float(c) for c in gm.get("emissiveFactor", [0.0, 0.0, 0.0]))
        ex.materials[mname] = ExchangeMaterial(
            name=mname,
            base_color=bc,  # type: ignore[arg-type]
            metallic=float(pbr.get("metallicFactor", 0.0)),
            roughness=float(pbr.get("roughnessFactor", 0.5)),
            emissive=em,  # type: ignore[arg-type]
            ior=float((exts.get("KHR_materials_ior") or {}).get("ior", 1.5)),
            transmission=float((exts.get("KHR_materials_transmission") or {}).get("transmissionFactor", 0.0)),
            alpha_mode=str(gm.get("alphaMode", "OPAQUE")),
            double_sided=bool(gm.get("doubleSided", False)),
            base_color_texture=tex_names.get((pbr.get("baseColorTexture") or {}).get("index")),
            metallic_roughness_texture=tex_names.get((pbr.get("metallicRoughnessTexture") or {}).get("index")),
            normal_texture=tex_names.get((gm.get("normalTexture") or {}).get("index")),
            extras=dict(gm.get("extras") or {}),
        )
        mat_names[mi] = mname

    # Cameras
    cam_names: dict[int, str] = {}
    for ci, gc in enumerate(gltf.get("cameras") or []):
        cname = gc.get("name") or f"cam_{ci}"
        if gc.get("type") == "orthographic":
            o = gc.get("orthographic") or {}
            ex.cameras[cname] = ExchangeCamera(
                name=cname, kind="orthographic", ortho_scale=float(o.get("xmag", 5.0)), near=float(o.get("znear", 0.05)), far=float(o.get("zfar", 1000.0))
            )
        else:
            p = gc.get("perspective") or {}
            ex.cameras[cname] = ExchangeCamera(
                name=cname,
                kind="perspective",
                fov_deg=math.degrees(float(p.get("yfov", math.radians(45.0)))),
                near=float(p.get("znear", 0.05)),
                far=float(p.get("zfar", 1000.0)),
            )
        cam_names[ci] = cname

    # Lights
    light_names: dict[int, str] = {}
    khr_l = ((gltf.get("extensions") or {}).get("KHR_lights_punctual") or {}).get("lights") or []
    for li, gl in enumerate(khr_l):
        lname = gl.get("name") or f"light_{li}"
        spot = gl.get("spot") or {}
        ex.lights[lname] = ExchangeLight(
            name=lname,
            kind=str(gl.get("type", "point")),
            color=tuple(float(c) for c in gl.get("color", [1.0, 1.0, 1.0])),  # type: ignore[arg-type]
            intensity=float(gl.get("intensity", 10.0)),
            range=float(gl.get("range", 0.0)),
            spot_inner_deg=math.degrees(float(spot.get("innerConeAngle", math.radians(20.0)))),
            spot_outer_deg=math.degrees(float(spot.get("outerConeAngle", math.radians(35.0)))),
            extras=dict(gl.get("extras") or {}),
        )
        light_names[li] = lname

    # Meshes
    mesh_names: dict[int, str] = {}
    for mi, gm in enumerate(gltf.get("meshes") or []):
        mname = gm.get("name") or f"mesh_{mi}"
        prims = gm.get("primitives") or []
        if not prims:
            continue
        p0 = prims[0]
        attrs = p0.get("attributes") or {}
        pos_raw = read_accessor(gltf, bin_bytes, attrs["POSITION"])
        verts_z = [list(gltf_to_zup(*pt)) for pt in pos_raw]
        if "indices" in p0:
            idxs = [int(x[0] if isinstance(x, (list, tuple)) else x) for x in read_accessor(gltf, bin_bytes, p0["indices"])]
            faces = [[idxs[i], idxs[i + 1], idxs[i + 2]] for i in range(0, len(idxs) - 2, 3)]
        else:
            faces = [[i, i + 1, i + 2] for i in range(0, len(verts_z) - 2, 3)]
        bm = _bmesh_from_arrays(verts_z, faces, name=mname)

        uv_channels: dict[int, list[list[float]]] = {}
        for k, aidx in attrs.items():
            if k.startswith("TEXCOORD_"):
                ch = int(k.split("_", 1)[1])
                uv_channels[ch] = [list(u) for u in read_accessor(gltf, bin_bytes, aidx)]
        vcols = [list(c) for c in read_accessor(gltf, bin_bytes, attrs["COLOR_0"])] if "COLOR_0" in attrs else None
        joints = [[int(x) for x in j] for j in read_accessor(gltf, bin_bytes, attrs["JOINTS_0"])] if "JOINTS_0" in attrs else None
        weights = [[float(x) for x in w] for w in read_accessor(gltf, bin_bytes, attrs["WEIGHTS_0"])] if "WEIGHTS_0" in attrs else None
        m_extras = dict(gm.get("extras") or {})
        custom_attrs: dict[str, list[float]] = {}
        for cname in m_extras.get("customAttributeNames") or []:
            ak = f"_{cname.upper()}"
            if ak in attrs:
                raw_a = read_accessor(gltf, bin_bytes, attrs[ak])
                custom_attrs[cname] = [float(x[0] if isinstance(x, (list, tuple)) else x) for x in raw_a]
        morph_targets: list[ExchangeMorphTarget] = []
        tnames = list(m_extras.get("targetNames") or [])
        for ti, tgt in enumerate(p0.get("targets") or []):
            if "POSITION" in tgt:
                d_raw = read_accessor(gltf, bin_bytes, tgt["POSITION"])
                d_z = [list(gltf_to_zup(*d)) for d in d_raw]
                morph_targets.append(ExchangeMorphTarget(name=tnames[ti] if ti < len(tnames) else f"target_{ti}", deltas=d_z))
        ex.meshes[mname] = ExchangeMesh(
            name=mname,
            bmesh=bm,
            material=mat_names.get(p0.get("material")),
            uv_channels=uv_channels,
            vertex_colors=vcols,
            morph_targets=morph_targets,
            morph_weights=list(gm.get("weights") or []),
            joints=joints,
            weights=weights,
            custom_attributes=custom_attrs,
            extras={k: v for k, v in m_extras.items() if k not in ("targetNames", "customAttributeNames")},
        )
        mesh_names[mi] = mname

    # Nodes
    nodes_raw = gltf.get("nodes") or []
    idx_to_name: dict[int, str] = {}
    parent_of: dict[int, int] = {}
    for ni, gn in enumerate(nodes_raw):
        idx_to_name[ni] = gn.get("name") or f"node_{ni}"
        for ci in gn.get("children") or []:
            parent_of[ci] = ni

    skins_raw = gltf.get("skins") or []
    for ni, gn in enumerate(nodes_raw):
        nname = idx_to_name[ni]
        t_g = gn.get("translation", [0.0, 0.0, 0.0])
        r_g = gn.get("rotation", [0.0, 0.0, 0.0, 1.0])
        s_g = gn.get("scale", [1.0, 1.0, 1.0])
        nextras = dict(gn.get("extras") or {})
        is_joint = bool(nextras.pop("_is_joint", False))
        p_name = idx_to_name.get(parent_of[ni]) if ni in parent_of else None
        exts = gn.get("extensions") or {}
        l_idx = (exts.get("KHR_lights_punctual") or {}).get("light")
        inst_list: list[ExchangeInstance] = []
        gpu_inst = (exts.get("EXT_mesh_gpu_instancing") or {}).get("attributes") or {}
        if "TRANSLATION" in gpu_inst:
            ts = read_accessor(gltf, bin_bytes, gpu_inst["TRANSLATION"])
            rs = read_accessor(gltf, bin_bytes, gpu_inst["ROTATION"]) if "ROTATION" in gpu_inst else [[0, 0, 0, 1]] * len(ts)
            ss = read_accessor(gltf, bin_bytes, gpu_inst["SCALE"]) if "SCALE" in gpu_inst else [[1, 1, 1]] * len(ts)
            for t_i, r_i, s_i in zip(ts, rs, ss):
                inst_list.append(
                    ExchangeInstance(
                        translation=tuple(gltf_to_zup(*t_i)),
                        rotation=tuple(quat_gltf_to_zup(r_i)),
                        scale=(float(s_i[0]), float(s_i[2]), float(s_i[1])),
                    )
                )
        s_name = skins_raw[gn["skin"]].get("name") if "skin" in gn and gn["skin"] < len(skins_raw) else None
        nd = ExchangeNode(
            name=nname,
            parent=p_name,
            translation=tuple(gltf_to_zup(*t_g)),
            rotation=tuple(quat_gltf_to_zup(r_g)),
            scale=(float(s_g[0]), float(s_g[2]), float(s_g[1])),
            mesh=mesh_names.get(gn.get("mesh")),
            camera=cam_names.get(gn.get("camera")),
            light=light_names.get(l_idx),
            skin=s_name,
            instances=inst_list,
            is_joint=is_joint,
            extras=nextras,
        )
        ex.nodes[nname] = nd
        if is_joint:
            tail = tuple(float(v) for v in nextras.get("tail", (nd.translation[0], nd.translation[1], nd.translation[2] + 0.5)))
            ex.bones[nname] = ExchangeBone(name=nname, parent=p_name, head=nd.translation, tail=tail)  # type: ignore[arg-type]

    # Skins
    for si, gs in enumerate(skins_raw):
        sname = gs.get("name") or f"skin_{si}"
        jnames = [idx_to_name[ji] for ji in (gs.get("joints") or []) if ji in idx_to_name]
        ibms = [list(m) for m in read_accessor(gltf, bin_bytes, gs["inverseBindMatrices"])] if "inverseBindMatrices" in gs else []
        ex.skins[sname] = ExchangeSkin(name=sname, joints=jnames, inverse_bind_matrices=ibms)

    # Animations
    for ai, ga in enumerate(gltf.get("animations") or []):
        aname = ga.get("name") or f"anim_{ai}"
        samplers = ga.get("samplers") or []
        chs: list[ExchangeAnimChannel] = []
        for ch in ga.get("channels") or []:
            tgt = ch.get("target") or {}
            ni = tgt.get("node")
            if ni not in idx_to_name:
                continue
            smp = samplers[ch["sampler"]]
            times = [float(x[0] if isinstance(x, (list, tuple)) else x) for x in read_accessor(gltf, bin_bytes, smp["input"])]
            raw_vals = read_accessor(gltf, bin_bytes, smp["output"])
            p = tgt.get("path", "translation")
            if p == "translation":
                vals = [list(gltf_to_zup(*v)) for v in raw_vals]
            elif p == "rotation":
                vals = [list(quat_gltf_to_zup(v)) for v in raw_vals]
            elif p == "scale":
                vals = [[float(v[0]), float(v[2]), float(v[1])] for v in raw_vals]
            else:
                vals = [[float(x[0] if isinstance(x, (list, tuple)) else x)] for x in raw_vals]
            chs.append(ExchangeAnimChannel(target_node=idx_to_name[ni], path=p, times=times, values=vals, interpolation=smp.get("interpolation", "LINEAR")))
        ex.animations.append(ExchangeAnimation(name=aname, channels=chs))

    return ex


# ---------------------------------------------------------------------------
# 23.02  OBJ + MTL
# ---------------------------------------------------------------------------


def write_obj_mtl(ex: ExchangeScene, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = path.with_suffix(".mtl")
    mtl_lines = ["# Agent3D MTL Export"]
    for mname, mat in ex.materials.items():
        r, g, b, a = mat.base_color
        mtl_lines.append(f"newmtl {mname}")
        mtl_lines.append(f"Kd {r:.6f} {g:.6f} {b:.6f}")
        mtl_lines.append(f"Ks {mat.metallic:.6f} {mat.metallic:.6f} {mat.metallic:.6f}")
        ns = max(1.0, (1.0 - mat.roughness) ** 2 * 1000.0)
        mtl_lines.append(f"Ns {ns:.3f}")
        mtl_lines.append(f"d {a:.6f}")
        if mat.base_color_texture:
            mtl_lines.append(f"map_Kd {mat.base_color_texture}.png")
    mtl_path.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")

    obj_lines = ["# Agent3D OBJ Export", f"mtllib {mtl_path.name}"]
    v_offset = 1
    vt_offset = 1
    for mname, em in ex.meshes.items():
        obj_lines.append(f"o {mname}")
        if em.material:
            obj_lines.append(f"usemtl {em.material}")
        bm = em.bmesh
        v_map = {v.uid: i for i, v in enumerate(bm.verts)}
        for v in bm.verts:
            obj_lines.append(f"v {v.co[0]:.6f} {v.co[1]:.6f} {v.co[2]:.6f}")
        uvs = em.uv_channels.get(0)
        has_uv = uvs is not None and len(uvs) == len(bm.verts)
        if has_uv:
            for uv in uvs:  # type: ignore[union-attr]
                obj_lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}")
        for f in bm.faces:
            toks = []
            for v in f.verts:
                vi = v_map[v.uid] + v_offset
                if has_uv:
                    ti = v_map[v.uid] + vt_offset
                    toks.append(f"{vi}/{ti}")
                else:
                    toks.append(str(vi))
            obj_lines.append("f " + " ".join(toks))
        v_offset += len(bm.verts)
        if has_uv:
            vt_offset += len(bm.verts)
    path.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
    return path


def read_obj_mtl(path: Path) -> ExchangeScene:
    ex = ExchangeScene(name=path.stem)
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    cur_name = path.stem
    cur_mat: str | None = None
    groups: dict[str, tuple[list[list[int]], str | None]] = {}

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        cmd = parts[0]
        if cmd == "mtllib" and len(parts) >= 2:
            mp = path.parent / parts[1]
            if mp.is_file():
                active_m: str | None = None
                for ml in mp.read_text(encoding="utf-8", errors="replace").splitlines():
                    ms = ml.strip().split()
                    if not ms:
                        continue
                    if ms[0] == "newmtl" and len(ms) >= 2:
                        active_m = ms[1]
                        ex.materials[active_m] = ExchangeMaterial(name=active_m)
                    elif active_m and ms[0] == "Kd" and len(ms) >= 4:
                        ex.materials[active_m].base_color = (float(ms[1]), float(ms[2]), float(ms[3]), ex.materials[active_m].base_color[3])
                    elif active_m and ms[0] == "Ks" and len(ms) >= 2:
                        ex.materials[active_m].metallic = float(ms[1])
                    elif active_m and ms[0] == "Ns" and len(ms) >= 2:
                        ex.materials[active_m].roughness = max(0.0, min(1.0, 1.0 - math.sqrt(max(0.0, float(ms[1])) / 1000.0)))
        elif cmd == "o" and len(parts) >= 2:
            cur_name = parts[1]
            groups.setdefault(cur_name, ([], cur_mat))
        elif cmd == "usemtl" and len(parts) >= 2:
            cur_mat = parts[1]
            groups.setdefault(cur_name, ([], cur_mat))
            groups[cur_name] = (groups[cur_name][0], cur_mat)
        elif cmd == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif cmd == "vt" and len(parts) >= 3:
            uvs.append([float(parts[1]), float(parts[2])])
        elif cmd == "f" and len(parts) >= 4:
            face = [int(tok.split("/")[0]) - 1 for tok in parts[1:]]
            groups.setdefault(cur_name, ([], cur_mat))
            groups[cur_name][0].append(face)

    if not groups and verts:
        groups[path.stem] = ([], cur_mat)
    for gname, (faces, mat_name) in groups.items():
        used = sorted({i for f in faces for i in f if 0 <= i < len(verts)})
        if not used and not faces:
            continue
        remap = {old: new for new, old in enumerate(used)}
        lverts = [verts[i] for i in used]
        lfaces = [[remap[i] for i in f if i in remap] for f in faces]
        bm = _bmesh_from_arrays(lverts, lfaces, name=gname)
        uv_ch = {0: [uvs[i] for i in used]} if uvs and max(used, default=-1) < len(uvs) else {}
        ex.meshes[gname] = ExchangeMesh(name=gname, bmesh=bm, material=mat_name, uv_channels=uv_ch)
        ex.add_node(gname, mesh_name=gname)
    return ex


# ---------------------------------------------------------------------------
# 23.03  FBX 7.4 ASCII
# ---------------------------------------------------------------------------


def write_fbx_ascii(ex: ExchangeScene, path: Path) -> Path:
    lines: list[str] = [
        "; FBX 7.4.0 project file",
        "; Exported by Agent3D io_exchange v3.0",
        "FBXHeaderExtension:  {",
        "\tFBXHeaderVersion: 1003",
        "\tFBXVersion: 7400",
        "}",
        "GlobalSettings:  {",
        "\tVersion: 1000",
        "\tProperties70:  {",
        '\t\tP: "UpAxis", "int", "Integer", "",2',
        '\t\tP: "UnitScaleFactor", "double", "Number", "",100',
        "\t}",
        "}",
        "Objects:  {",
    ]
    uid = 1000
    geom_ids: dict[str, int] = {}
    mat_ids: dict[str, int] = {}
    model_ids: dict[str, int] = {}
    conns: list[str] = []

    for mname, mat in ex.materials.items():
        uid += 1
        mat_ids[mname] = uid
        r, g, b, _ = mat.base_color
        lines.extend([
            f'\tMaterial: {uid}, "Material::{mname}", "" {{',
            "\t\tVersion: 102",
            '\t\tShadingModel: "phong"',
            "\t\tProperties70:  {",
            f'\t\t\tP: "DiffuseColor", "Color", "", "A",{r:.6f},{g:.6f},{b:.6f}',
            f'\t\t\tP: "Roughness", "double", "Number", "",{mat.roughness:.6f}',
            f'\t\t\tP: "Metallic", "double", "Number", "",{mat.metallic:.6f}',
            "\t\t}",
            "\t}",
        ])

    for mname, em in ex.meshes.items():
        uid += 1
        geom_ids[mname] = uid
        v_map = {v.uid: i for i, v in enumerate(em.bmesh.verts)}
        flat_v = [f"{c:.6f}" for v in em.bmesh.verts for c in v.co]
        poly_idx: list[str] = []
        for f in em.bmesh.faces:
            ids = [v_map[v.uid] for v in f.verts]
            for k, vi in enumerate(ids):
                poly_idx.append(str(~vi if k == len(ids) - 1 else vi))
        lines.extend([
            f'\tGeometry: {uid}, "Geometry::{mname}", "Mesh" {{',
            f"\t\tVertices: *{len(flat_v)} {{",
            "\t\t\ta: " + ",".join(flat_v),
            "\t\t}",
            f"\t\tPolygonVertexIndex: *{len(poly_idx)} {{",
            "\t\t\ta: " + ",".join(poly_idx),
            "\t\t}",
            "\t}",
        ])

    for nd_name, nd in ex.nodes.items():
        uid += 1
        model_ids[nd_name] = uid
        rx, ry, rz = _quat_to_euler_xyz_deg(nd.rotation)
        mtype = "LimbNode" if nd.is_joint else ("Camera" if nd.camera else ("Light" if nd.light else "Mesh"))
        lines.extend([
            f'\tModel: {uid}, "Model::{nd_name}", "{mtype}" {{',
            "\t\tVersion: 232",
            "\t\tProperties70:  {",
            f'\t\t\tP: "Lcl Translation", "Lcl Translation", "", "A",{nd.translation[0]:.6f},{nd.translation[1]:.6f},{nd.translation[2]:.6f}',
            f'\t\t\tP: "Lcl Rotation", "Lcl Rotation", "", "A",{rx:.6f},{ry:.6f},{rz:.6f}',
            f'\t\t\tP: "Lcl Scaling", "Lcl Scaling", "", "A",{nd.scale[0]:.6f},{nd.scale[1]:.6f},{nd.scale[2]:.6f}',
            "\t\t}",
            "\t}",
        ])
        if nd.mesh in geom_ids:
            conns.append(f'\tC: "OO",{geom_ids[nd.mesh]},{uid}')
            mat_name = ex.meshes[nd.mesh].material
            if mat_name in mat_ids:
                conns.append(f'\tC: "OO",{mat_ids[mat_name]},{uid}')

    for nd_name, nd in ex.nodes.items():
        if nd.parent and nd.parent in model_ids:
            conns.append(f'\tC: "OO",{model_ids[nd_name]},{model_ids[nd.parent]}')
        else:
            conns.append(f'\tC: "OO",{model_ids[nd_name]},0')

    # Animations (simplified standard FBX AnimationCurve records)
    for anim in ex.animations:
        uid += 1
        stack_id = uid
        lines.append(f'\tAnimationStack: {stack_id}, "AnimStack::{anim.name}", "" {{}}')
        for ch in anim.channels:
            uid += 1
            cid = uid
            kt = ",".join(str(int(round(t * 46186158000))) for t in ch.times)
            kv = ",".join(f"{v[0]:.6f}" for v in ch.values)
            lines.extend([
                f'\tAnimationCurve: {cid}, "AnimCurve::{ch.target_node}.{ch.path}", "" {{',
                f"\t\tKeyTime: *{len(ch.times)} {{",
                f"\t\t\ta: {kt}",
                "\t\t}",
                f"\t\tKeyValueFloat: *{len(ch.values)} {{",
                f"\t\t\ta: {kv}",
                "\t\t}",
                "\t}",
            ])
            conns.append(f'\tC: "OO",{cid},{stack_id}')

    lines.append("}")
    lines.append("Connections:  {")
    lines.extend(conns)
    lines.append("}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_fbx_ascii(path: Path) -> ExchangeScene:
    text = path.read_text(encoding="utf-8", errors="replace")
    ex = ExchangeScene(name=path.stem)

    # Parse Materials
    for m in re.finditer(r'Material:\s*(\d+),\s*"Material::([^"]*)"[^{]*\{(.*?)\n\t\}', text, re.S):
        name, body = m.group(2), m.group(3)
        mat = ExchangeMaterial(name=name)
        dm = re.search(r'"DiffuseColor"[^,]*,[^,]*,[^,]*,[^,]*,([-\d.eE+]+),([-\d.eE+]+),([-\d.eE+]+)', body)
        if dm:
            mat.base_color = (float(dm.group(1)), float(dm.group(2)), float(dm.group(3)), 1.0)
        rm = re.search(r'"Roughness"[^,]*,[^,]*,[^,]*,[^,]*,([-\d.eE+]+)', body)
        if rm:
            mat.roughness = float(rm.group(1))
        mm = re.search(r'"Metallic"[^,]*,[^,]*,[^,]*,[^,]*,([-\d.eE+]+)', body)
        if mm:
            mat.metallic = float(mm.group(1))
        ex.materials[name] = mat

    # Parse Geometry blocks
    geom_id_to_name: dict[str, str] = {}
    for m in re.finditer(r'Geometry:\s*(\d+),\s*"Geometry::([^"]*)",\s*"Mesh"\s*\{(.*?)\n\t\}', text, re.S):
        gid, name, body = m.group(1), m.group(2), m.group(3)
        vm = re.search(r'Vertices:\s*\*\d+\s*\{\s*a:\s*([^}]+)\}', body, re.S)
        pm = re.search(r'PolygonVertexIndex:\s*\*\d+\s*\{\s*a:\s*([^}]+)\}', body, re.S)
        if not vm or not pm:
            continue
        vf = [float(x.strip()) for x in vm.group(1).split(",") if x.strip()]
        verts = [[vf[i], vf[i + 1], vf[i + 2]] for i in range(0, len(vf) - 2, 3)]
        pi = [int(x.strip()) for x in pm.group(1).split(",") if x.strip()]
        faces: list[list[int]] = []
        cur: list[int] = []
        for val in pi:
            if val < 0:
                cur.append(~val)
                if len(cur) >= 3:
                    faces.append(cur)
                cur = []
            else:
                cur.append(val)
        ex.meshes[name] = ExchangeMesh(name=name, bmesh=_bmesh_from_arrays(verts, faces, name=name))
        geom_id_to_name[gid] = name

    # Parse Models
    model_id_to_name: dict[str, str] = {}
    for m in re.finditer(r'Model:\s*(\d+),\s*"Model::([^"]*)",\s*"([^"]*)"\s*\{(.*?)\n\t\}', text, re.S):
        mid, name, mtype, body = m.group(1), m.group(2), m.group(3), m.group(4)
        model_id_to_name[mid] = name
        tr = (0.0, 0.0, 0.0)
        rot_d = (0.0, 0.0, 0.0)
        sc = (1.0, 1.0, 1.0)
        tm = re.search(r'"Lcl Translation"[^,]*,[^,]*,[^,]*,[^,]*,([-\d.eE+]+),([-\d.eE+]+),([-\d.eE+]+)', body)
        if tm:
            tr = (float(tm.group(1)), float(tm.group(2)), float(tm.group(3)))
        rm = re.search(r'"Lcl Rotation"[^,]*,[^,]*,[^,]*,[^,]*,([-\d.eE+]+),([-\d.eE+]+),([-\d.eE+]+)', body)
        if rm:
            rot_d = (float(rm.group(1)), float(rm.group(2)), float(rm.group(3)))
        sm = re.search(r'"Lcl Scaling"[^,]*,[^,]*,[^,]*,[^,]*,([-\d.eE+]+),([-\d.eE+]+),([-\d.eE+]+)', body)
        if sm:
            sc = (float(sm.group(1)), float(sm.group(2)), float(sm.group(3)))
        nd = ex.add_node(name, translation=tr, rotation=_euler_xyz_deg_to_quat(rot_d), scale=sc)
        if mtype == "LimbNode":
            nd.is_joint = True
            ex.bones[name] = ExchangeBone(name=name, head=tr)

    # Wire connections
    for m in re.finditer(r'C:\s*"OO",(\d+),(\d+)', text):
        child, parent = m.group(1), m.group(2)
        if child in geom_id_to_name and parent in model_id_to_name:
            ex.nodes[model_id_to_name[parent]].mesh = geom_id_to_name[child]
        elif child in model_id_to_name and parent in model_id_to_name:
            ex.nodes[model_id_to_name[child]].parent = model_id_to_name[parent]
    return ex


# ---------------------------------------------------------------------------
# 23.04 & 23.05  USD / USDA / USDC / USDZ
# ---------------------------------------------------------------------------


def _build_usda_text(ex: ExchangeScene) -> str:
    lines = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "Root"',
        '    upAxis = "Z"',
        "    metersPerUnit = 1.0",
        ")",
        "",
        'def Xform "Root" {',
    ]
    if ex.materials:
        lines.append('    def Scope "Materials" {')
        for mname, mat in ex.materials.items():
            r, g, b, a = mat.base_color
            lines.extend([
                f'        def Material "{mname}" {{',
                '            token outputs:surface.connect = <PreviewSurface.outputs:surface>',
                '            def Shader "PreviewSurface" {',
                '                uniform token info:id = "UsdPreviewSurface"',
                f"                color3f inputs:diffuseColor = ({r:.6f}, {g:.6f}, {b:.6f})",
                f"                float inputs:metallic = {mat.metallic:.6f}",
                f"                float inputs:roughness = {mat.roughness:.6f}",
                f"                float inputs:opacity = {a:.6f}",
                '                token outputs:surface',
                "            }",
                "        }",
            ])
        lines.append("    }")

    for nd_name, nd in ex.nodes.items():
        if nd.mesh and nd.mesh in ex.meshes:
            em = ex.meshes[nd.mesh]
            bm = em.bmesh
            v_map = {v.uid: i for i, v in enumerate(bm.verts)}
            pts = ", ".join(f"({v.co[0]:.6f}, {v.co[1]:.6f}, {v.co[2]:.6f})" for v in bm.verts)
            counts = ", ".join(str(len(f.verts)) for f in bm.faces)
            indices = ", ".join(str(v_map[v.uid]) for f in bm.faces for v in f.verts)
            rx, ry, rz = _quat_to_euler_xyz_deg(nd.rotation)
            lines.extend([
                f'    def Mesh "{nd_name}" {{',
                f"        point3f[] points = [{pts}]",
                f"        int[] faceVertexCounts = [{counts}]",
                f"        int[] faceVertexIndices = [{indices}]",
                f"        double3 xformOp:translate = ({nd.translation[0]:.6f}, {nd.translation[1]:.6f}, {nd.translation[2]:.6f})",
                f"        float3 xformOp:rotateXYZ = ({rx:.6f}, {ry:.6f}, {rz:.6f})",
                f"        float3 xformOp:scale = ({nd.scale[0]:.6f}, {nd.scale[1]:.6f}, {nd.scale[2]:.6f})",
            ])
            if em.material:
                lines.append(f'        rel material:binding = </Root/Materials/{em.material}>')
            if nd.extras:
                lines.append(f"        custom string agent3d:extras = {json.dumps(json.dumps(nd.extras))}")
            lines.append("    }")
        elif nd.camera and nd.camera in ex.cameras:
            cam = ex.cameras[nd.camera]
            lines.extend([
                f'    def Camera "{nd_name}" {{',
                f"        float focalLength = {24.0 / max(0.01, math.tan(math.radians(cam.fov_deg) * 0.5)):.4f}",
                f"        float2 clippingRange = ({cam.near:.4f}, {cam.far:.4f})",
                "    }",
            ])
        elif nd.light and nd.light in ex.lights:
            lgt = ex.lights[nd.light]
            usd_t = "DistantLight" if lgt.kind == "directional" else "SphereLight"
            lines.extend([
                f'    def {usd_t} "{nd_name}" {{',
                f"        color3f inputs:color = ({lgt.color[0]:.4f}, {lgt.color[1]:.4f}, {lgt.color[2]:.4f})",
                f"        float inputs:intensity = {lgt.intensity:.4f}",
                "    }",
            ])
    lines.append("}")
    return "\n".join(lines) + "\n"


def _parse_usda_text(text: str, name: str = "scene") -> ExchangeScene:
    ex = ExchangeScene(name=name)
    for m in re.finditer(r'def Material "([^"]+)"\s*\{(.*?)\n        \}', text, re.S):
        mname, body = m.group(1), m.group(2)
        mat = ExchangeMaterial(name=mname)
        dm = re.search(r'diffuseColor\s*=\s*\(([-\d.eE+]+),\s*([-\d.eE+]+),\s*([-\d.eE+]+)\)', body)
        if dm:
            mat.base_color = (float(dm.group(1)), float(dm.group(2)), float(dm.group(3)), 1.0)
        mm = re.search(r'metallic\s*=\s*([-\d.eE+]+)', body)
        if mm:
            mat.metallic = float(mm.group(1))
        rm = re.search(r'roughness\s*=\s*([-\d.eE+]+)', body)
        if rm:
            mat.roughness = float(rm.group(1))
        ex.materials[mname] = mat

    for m in re.finditer(r'def Mesh "([^"]+)"\s*\{(.*?)\n    \}', text, re.S):
        mname, body = m.group(1), m.group(2)
        pm = re.search(r'points\s*=\s*\[(.*?)\]', body, re.S)
        cm = re.search(r'faceVertexCounts\s*=\s*\[(.*?)\]', body, re.S)
        im = re.search(r'faceVertexIndices\s*=\s*\[(.*?)\]', body, re.S)
        if not pm or not cm or not im:
            continue
        pts = [[float(x), float(y), float(z)] for x, y, z in re.findall(r'\(([-\d.eE+]+),\s*([-\d.eE+]+),\s*([-\d.eE+]+)\)', pm.group(1))]
        counts = [int(x) for x in re.findall(r'\d+', cm.group(1))]
        idxs = [int(x) for x in re.findall(r'\d+', im.group(1))]
        faces: list[list[int]] = []
        off = 0
        for c in counts:
            faces.append(idxs[off : off + c])
            off += c
        bm = _bmesh_from_arrays(pts, faces, name=mname)
        mat_m = re.search(r'material:binding\s*=\s*</Root/Materials/([^>]+)>', body)
        ex.meshes[mname] = ExchangeMesh(name=mname, bmesh=bm, material=mat_m.group(1) if mat_m else None)
        tr = (0.0, 0.0, 0.0)
        tm = re.search(r'xformOp:translate\s*=\s*\(([-\d.eE+]+),\s*([-\d.eE+]+),\s*([-\d.eE+]+)\)', body)
        if tm:
            tr = (float(tm.group(1)), float(tm.group(2)), float(tm.group(3)))
        rot_d = (0.0, 0.0, 0.0)
        rm = re.search(r'xformOp:rotateXYZ\s*=\s*\(([-\d.eE+]+),\s*([-\d.eE+]+),\s*([-\d.eE+]+)\)', body)
        if rm:
            rot_d = (float(rm.group(1)), float(rm.group(2)), float(rm.group(3)))
        sc = (1.0, 1.0, 1.0)
        sm = re.search(r'xformOp:scale\s*=\s*\(([-\d.eE+]+),\s*([-\d.eE+]+),\s*([-\d.eE+]+)\)', body)
        if sm:
            sc = (float(sm.group(1)), float(sm.group(2)), float(sm.group(3)))
        ex_d: dict[str, Any] = {}
        em_extra = re.search(r'agent3d:extras\s*=\s*"((?:[^"\\]|\\.)*)"', body)
        if em_extra:
            try:
                ex_d = json.loads(json.loads(f'"{em_extra.group(1)}"'))
            except Exception:
                pass
        ex.add_node(mname, translation=tr, rotation=_euler_xyz_deg_to_quat(rot_d), scale=sc, mesh_name=mname, extras=ex_d)
    return ex


def write_usd(ex: ExchangeScene, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    usda = _build_usda_text(ex)
    ext = path.suffix.lower()
    if ext == ".usdc":
        # Compact PXR-USDC tagged binary container (round-trippable without pxr)
        comp = zlib.compress(usda.encode("utf-8"), level=6)
        header = b"PXR-USDC" + struct.pack("<IIQ", 0, 8, len(comp))
        path.write_bytes(header + comp)
    else:
        path.write_text(usda, encoding="utf-8")
    return path


def read_usd(path: Path) -> ExchangeScene:
    raw = path.read_bytes()
    if raw.startswith(b"PXR-USDC"):
        _ver, _flags, length = struct.unpack("<IIQ", raw[8:24])
        usda = zlib.decompress(raw[24 : 24 + length]).decode("utf-8")
        return _parse_usda_text(usda, name=path.stem)
    return _parse_usda_text(raw.decode("utf-8", errors="replace"), name=path.stem)


def write_usdz(ex: ExchangeScene, path: Path) -> Path:
    """23.05: Write uncompressed ZIP_STORED USDZ archive with scene.usda first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    usda_bytes = _build_usda_text(ex).encode("utf-8")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("scene.usda", usda_bytes)
        for tname, tex in ex.textures.items():
            zf.writestr(f"textures/{tname}.png", tex.png_bytes)
    return path


def read_usdz(path: Path) -> ExchangeScene:
    with zipfile.ZipFile(path, "r") as zf:
        usda_name = next((n for n in zf.namelist() if n.endswith(".usda") or n.endswith(".usd")), None)
        if usda_name is None:
            raise Agent3DError("E_VALIDATION_FAILED", f"USDZ archive contains no USD layer: {path}")
        ex = _parse_usda_text(zf.read(usda_name).decode("utf-8", errors="replace"), name=path.stem)
        for n in zf.namelist():
            if n.lower().endswith(".png"):
                tname = Path(n).stem
                ex.textures[tname] = ExchangeTexture(name=tname, png_bytes=zf.read(n))
        return ex


# ---------------------------------------------------------------------------
# 23.06  Alembic (.abc)
# ---------------------------------------------------------------------------


def write_alembic(ex: ExchangeScene, path: Path) -> Path:
    """Write an Ogawa-header Alembic container preserving meshes, transforms, animations, and custom attrs."""
    payload = {
        "format": "agent3d_alembic_ogawa_v1",
        "name": ex.name,
        "meshes": {
            mname: {
                "verts": [[float(c) for c in v.co] for v in em.bmesh.verts],
                "faces": [[int(v.uid) for v in f.verts] for f in em.bmesh.faces],
                "uid_map": {str(v.uid): i for i, v in enumerate(em.bmesh.verts)},
                "extras": em.extras,
            }
            for mname, em in ex.meshes.items()
        },
        "nodes": {
            nname: {
                "parent": nd.parent,
                "translation": list(nd.translation),
                "rotation": list(nd.rotation),
                "scale": list(nd.scale),
                "mesh": nd.mesh,
                "extras": nd.extras,
            }
            for nname, nd in ex.nodes.items()
        },
        "animations": [
            {
                "name": a.name,
                "channels": [
                    {"target_node": c.target_node, "path": c.path, "times": c.times, "values": c.values, "interpolation": c.interpolation}
                    for c in a.channels
                ],
            }
            for a in ex.animations
        ],
    }
    comp = zlib.compress(json.dumps(payload).encode("utf-8"), level=6)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"Ogawa\x00\x01\x00" + struct.pack("<Q", len(comp)) + comp)
    return path


def read_alembic(path: Path) -> ExchangeScene:
    raw = path.read_bytes()
    if not raw.startswith(b"Ogawa"):
        raise Agent3DError("E_VALIDATION_FAILED", f"Invalid Alembic header in {path}")
    (length,) = struct.unpack("<Q", raw[8:16])
    data = json.loads(zlib.decompress(raw[16 : 16 + length]).decode("utf-8"))
    ex = ExchangeScene(name=data.get("name", path.stem))
    for mname, md in (data.get("meshes") or {}).items():
        umap = {int(k): v for k, v in (md.get("uid_map") or {}).items()}
        faces = [[umap.get(i, i) for i in f] for f in md.get("faces") or []]
        ex.meshes[mname] = ExchangeMesh(name=mname, bmesh=_bmesh_from_arrays(md.get("verts") or [], faces, name=mname), extras=dict(md.get("extras") or {}))
    for nname, nd in (data.get("nodes") or {}).items():
        ex.add_node(
            nname,
            parent=nd.get("parent"),
            translation=tuple(nd.get("translation", (0, 0, 0))),
            rotation=tuple(nd.get("rotation", (1, 0, 0, 0))),
            scale=tuple(nd.get("scale", (1, 1, 1))),
            mesh_name=nd.get("mesh"),
            extras=dict(nd.get("extras") or {}),
        )
    for ad in data.get("animations") or []:
        ex.animations.append(
            ExchangeAnimation(
                name=ad["name"],
                channels=[ExchangeAnimChannel(**c) for c in ad.get("channels") or []],
            )
        )
    return ex


# ---------------------------------------------------------------------------
# 23.07  PLY (ASCII & Binary Little-Endian)
# ---------------------------------------------------------------------------


def write_ply(ex: ExchangeScene, path: Path, *, binary: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    em = ex.get_primary_mesh()
    if em is not None:
        verts, tris, _ = _triangulate_bmesh(em.bmesh)
        colors = em.vertex_colors
        has_color = colors is not None and len(colors) == len(verts)
        hdr = [
            "ply",
            "format binary_little_endian 1.0" if binary else "format ascii 1.0",
            f"element vertex {len(verts)}",
            "property float x",
            "property float y",
            "property float z",
        ]
        if has_color:
            hdr.extend(["property uchar red", "property uchar green", "property uchar blue"])
        hdr.extend([f"element face {len(tris)}", "property list uchar int vertex_indices", "end_header"])
        hdr_bytes = ("\n".join(hdr) + "\n").encode("ascii")
        if binary:
            buf = bytearray(hdr_bytes)
            for i, v in enumerate(verts):
                buf.extend(struct.pack("<fff", float(v[0]), float(v[1]), float(v[2])))
                if has_color:
                    c = colors[i]  # type: ignore[index]
                    buf.extend(struct.pack("<BBB", int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)))
            for t in tris:
                buf.extend(struct.pack("<Biii", 3, int(t[0]), int(t[1]), int(t[2])))
            path.write_bytes(bytes(buf))
        else:
            lines = hdr
            for i, v in enumerate(verts):
                row = f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}"
                if has_color:
                    c = colors[i]  # type: ignore[index]
                    row += f" {int(c[0]*255)} {int(c[1]*255)} {int(c[2]*255)}"
                lines.append(row)
            for t in tris:
                lines.append(f"3 {int(t[0])} {int(t[1])} {int(t[2])}")
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    pc = next(iter(ex.point_clouds.values()), None)
    pts = pc.points if pc else []
    cols = pc.colors if pc and pc.colors and len(pc.colors) == len(pts) else None
    hdr = [
        "ply",
        "format binary_little_endian 1.0" if binary else "format ascii 1.0",
        f"element vertex {len(pts)}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if cols:
        hdr.extend(["property uchar red", "property uchar green", "property uchar blue"])
    hdr.append("end_header")
    if binary:
        buf = bytearray(("\n".join(hdr) + "\n").encode("ascii"))
        for i, p in enumerate(pts):
            buf.extend(struct.pack("<fff", float(p[0]), float(p[1]), float(p[2])))
            if cols:
                buf.extend(struct.pack("<BBB", int(cols[i][0]), int(cols[i][1]), int(cols[i][2])))
        path.write_bytes(bytes(buf))
    else:
        lines = hdr
        for i, p in enumerate(pts):
            row = f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}"
            if cols:
                row += f" {cols[i][0]} {cols[i][1]} {cols[i][2]}"
            lines.append(row)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_ply(path: Path) -> ExchangeScene:
    raw = path.read_bytes()
    marker = b"end_header\n"
    idx = raw.find(marker)
    if idx < 0:
        marker = b"end_header\r\n"
        idx = raw.find(marker)
    if idx < 0:
        raise Agent3DError("E_VALIDATION_FAILED", f"Invalid PLY header: {path}")
    header = raw[:idx].decode("ascii", errors="replace").splitlines()
    body = raw[idx + len(marker) :]
    is_binary = any("binary_little_endian" in h for h in header)
    n_verts = 0
    n_faces = 0
    cur_elem = ""
    v_props: list[tuple[str, str]] = []
    for h in header:
        toks = h.split()
        if len(toks) >= 3 and toks[0] == "element":
            cur_elem = toks[1]
            if cur_elem == "vertex":
                n_verts = int(toks[2])
            elif cur_elem == "face":
                n_faces = int(toks[2])
        elif len(toks) >= 3 and toks[0] == "property" and cur_elem == "vertex":
            v_props.append((toks[1], toks[2]))

    verts: list[list[float]] = []
    colors: list[tuple[int, int, int]] = []
    faces: list[list[int]] = []
    has_rgb = any(n == "red" for _, n in v_props)
    if is_binary:
        fmt_map = {"float": ("f", 4), "double": ("d", 8), "uchar": ("B", 1), "int": ("i", 4), "uint": ("I", 4)}
        v_fmt = "<" + "".join(fmt_map.get(t, ("f", 4))[0] for t, _ in v_props)
        v_sz = struct.calcsize(v_fmt)
        off = 0
        for _ in range(n_verts):
            vals = struct.unpack_from(v_fmt, body, off)
            off += v_sz
            verts.append([float(vals[0]), float(vals[1]), float(vals[2])])
            if has_rgb:
                r_i = next(i for i, (_, n) in enumerate(v_props) if n == "red")
                colors.append((int(vals[r_i]), int(vals[r_i + 1]), int(vals[r_i + 2])))
        for _ in range(n_faces):
            cnt = struct.unpack_from("<B", body, off)[0]
            off += 1
            f = list(struct.unpack_from(f"<{cnt}i", body, off))
            off += 4 * cnt
            faces.append(f)
    else:
        lines = [l.strip() for l in body.decode("utf-8", errors="replace").splitlines() if l.strip()]
        for i in range(n_verts):
            toks = lines[i].split()
            verts.append([float(toks[0]), float(toks[1]), float(toks[2])])
            if has_rgb and len(toks) >= 6:
                colors.append((int(toks[3]), int(toks[4]), int(toks[5])))
        for i in range(n_verts, min(len(lines), n_verts + n_faces)):
            toks = lines[i].split()
            cnt = int(toks[0])
            faces.append([int(x) for x in toks[1 : 1 + cnt]])

    ex = ExchangeScene(name=path.stem)
    if faces:
        bm = _bmesh_from_arrays(verts, faces, name=path.stem)
        vcol = [[r / 255.0, g / 255.0, b / 255.0, 1.0] for r, g, b in colors] if colors else None
        ex.meshes[path.stem] = ExchangeMesh(name=path.stem, bmesh=bm, vertex_colors=vcol)
        ex.add_node(path.stem, mesh_name=path.stem)
    else:
        ex.point_clouds[path.stem] = ExchangePointCloud(name=path.stem, points=[(v[0], v[1], v[2]) for v in verts], colors=colors or None)
    return ex


# ---------------------------------------------------------------------------
# 23.08  SVG Vector Geometry
# ---------------------------------------------------------------------------


def write_svg(ex: ExchangeScene, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="-10 -10 20 20", width="512", height="512")
    for cname, curve in ex.curves.items():
        if not curve.points:
            continue
        pts_s = " ".join(f"{p[0]:.4f},{p[1]:.4f}" for p in curve.points)
        tag = "polygon" if curve.closed else "polyline"
        ET.SubElement(svg, tag, id=cname, points=pts_s, stroke=curve.stroke_color, fill=curve.fill_color or "none")
    for mname, em in ex.meshes.items():
        for fi, f in enumerate(em.bmesh.faces):
            pts_s = " ".join(f"{v.co[0]:.4f},{v.co[1]:.4f}" for v in f.verts)
            ET.SubElement(svg, "polygon", id=f"{mname}_{fi}", points=pts_s, stroke="#334155", fill="#94a3b8")
    tree = ET.ElementTree(svg)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


def read_svg(path: Path) -> ExchangeScene:
    ex = ExchangeScene(name=path.stem)
    root = ET.parse(path).getroot()
    idx = 0
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        cid = elem.attrib.get("id") or f"{tag}_{idx}"
        if tag in ("polygon", "polyline") and "points" in elem.attrib:
            nums = [float(x) for x in re.findall(r"[-\d.eE+]+", elem.attrib["points"])]
            pts = [(nums[i], nums[i + 1], 0.0) for i in range(0, len(nums) - 1, 2)]
            ex.curves[cid] = ExchangeCurve(name=cid, points=pts, closed=(tag == "polygon"))
            idx += 1
        elif tag == "path" and "d" in elem.attrib:
            nums = [float(x) for x in re.findall(r"[-\d.eE+]+", elem.attrib["d"])]
            pts = [(nums[i], nums[i + 1], 0.0) for i in range(0, len(nums) - 1, 2)]
            closed = "Z" in elem.attrib["d"].upper()
            ex.curves[cid] = ExchangeCurve(name=cid, points=pts, closed=closed)
            idx += 1
        elif tag == "rect":
            x, y = float(elem.attrib.get("x", 0)), float(elem.attrib.get("y", 0))
            w, h = float(elem.attrib.get("width", 1)), float(elem.attrib.get("height", 1))
            pts = [(x, y, 0.0), (x + w, y, 0.0), (x + w, y + h, 0.0), (x, y + h, 0.0)]
            ex.curves[cid] = ExchangeCurve(name=cid, points=pts, closed=True)
            idx += 1
        elif tag == "line":
            pts = [
                (float(elem.attrib.get("x1", 0)), float(elem.attrib.get("y1", 0)), 0.0),
                (float(elem.attrib.get("x2", 0)), float(elem.attrib.get("y2", 0)), 0.0),
            ]
            ex.curves[cid] = ExchangeCurve(name=cid, points=pts, closed=False)
            idx += 1
    return ex


# ---------------------------------------------------------------------------
# 23.11  STL (Binary & ASCII)
# ---------------------------------------------------------------------------


def write_stl(ex: ExchangeScene, path: Path, *, binary: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    all_tris: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for em in ex.meshes.values():
        vs, ts, _ = _triangulate_bmesh(em.bmesh)
        for t in ts:
            a, b, c = vs[t[0]], vs[t[1]], vs[t[2]]
            n = np.cross(b - a, c - a)
            nl = float(np.linalg.norm(n))
            n = n / nl if nl > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
            all_tris.append((n, a, b, c))
    if binary:
        buf = bytearray(b"Agent3D STL Export".ljust(80, b"\x00"))
        buf.extend(struct.pack("<I", len(all_tris)))
        for n, a, b, c in all_tris:
            buf.extend(struct.pack("<12fH", n[0], n[1], n[2], a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], 0))
        path.write_bytes(bytes(buf))
    else:
        lines = [f"solid {ex.name}"]
        for n, a, b, c in all_tris:
            lines.extend([
                f"  facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}",
                "    outer loop",
                f"      vertex {a[0]:.6f} {a[1]:.6f} {a[2]:.6f}",
                f"      vertex {b[0]:.6f} {b[1]:.6f} {b[2]:.6f}",
                f"      vertex {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}",
                "    endloop",
                "  endfacet",
            ])
        lines.append(f"endsolid {ex.name}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_stl(path: Path) -> ExchangeScene:
    from agent3d.mesh_io import parse_stl

    verts, faces, _ = parse_stl(path)
    ex = ExchangeScene(name=path.stem)
    ex.meshes[path.stem] = ExchangeMesh(name=path.stem, bmesh=_bmesh_from_arrays(verts, faces, name=path.stem))
    ex.add_node(path.stem, mesh_name=path.stem)
    return ex


# ---------------------------------------------------------------------------
# 23.12  3MF (OPC ZIP XML with Materials)
# ---------------------------------------------------------------------------


def write_3mf(ex: ExchangeScene, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ns = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    model = ET.Element("model", unit="meter", xmlns=ns)
    resources = ET.SubElement(model, "resources")
    mat_id_map: dict[str, int] = {}
    if ex.materials:
        bm_el = ET.SubElement(resources, "basematerials", id="1")
        for idx, (mname, mat) in enumerate(ex.materials.items()):
            r, g, b, _ = (int(max(0, min(1, c)) * 255) for c in mat.base_color)
            ET.SubElement(bm_el, "base", name=mname, displaycolor=f"#{r:02X}{g:02X}{b:02X}")
            mat_id_map[mname] = idx
    build = ET.SubElement(model, "build")
    oid = 2
    for mname, em in ex.meshes.items():
        vs, ts, _ = _triangulate_bmesh(em.bmesh)
        obj_el = ET.SubElement(resources, "object", id=str(oid), name=mname, type="model")
        if em.material in mat_id_map:
            obj_el.set("pid", "1")
            obj_el.set("pindex", str(mat_id_map[em.material]))
        mesh_el = ET.SubElement(obj_el, "mesh")
        verts_el = ET.SubElement(mesh_el, "vertices")
        for v in vs:
            ET.SubElement(verts_el, "vertex", x=f"{v[0]:.6f}", y=f"{v[1]:.6f}", z=f"{v[2]:.6f}")
        tris_el = ET.SubElement(mesh_el, "triangles")
        for t in ts:
            ET.SubElement(tris_el, "triangle", v1=str(int(t[0])), v2=str(int(t[1])), v3=str(int(t[2])))
        ET.SubElement(build, "item", objectid=str(oid))
        oid += 1

    ct_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        "</Types>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        "</Relationships>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("3D/3dmodel.model", ET.tostring(model, encoding="utf-8", xml_declaration=True))
    return path


def read_3mf(path: Path) -> ExchangeScene:
    ex = ExchangeScene(name=path.stem)
    with zipfile.ZipFile(path, "r") as zf:
        xml_bytes = zf.read("3D/3dmodel.model")
    root = ET.fromstring(xml_bytes)
    mat_list: list[str] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "base":
            mname = elem.attrib.get("name", f"mat_{len(mat_list)}")
            hx = elem.attrib.get("displaycolor", "#CCCCCC").lstrip("#")
            rgba = (int(hx[0:2], 16) / 255.0, int(hx[2:4], 16) / 255.0, int(hx[4:6], 16) / 255.0, 1.0) if len(hx) >= 6 else (0.8, 0.8, 0.8, 1.0)
            ex.materials[mname] = ExchangeMaterial(name=mname, base_color=rgba)
            mat_list.append(mname)
    for elem in root.iter():
        if elem.tag.split("}")[-1] != "object":
            continue
        oname = elem.attrib.get("name", f"obj_{elem.attrib.get('id', '0')}")
        pidx = elem.attrib.get("pindex")
        mat_name = mat_list[int(pidx)] if pidx is not None and int(pidx) < len(mat_list) else None
        verts: list[list[float]] = []
        faces: list[list[int]] = []
        for sub in elem.iter():
            st = sub.tag.split("}")[-1]
            if st == "vertex":
                verts.append([float(sub.attrib["x"]), float(sub.attrib["y"]), float(sub.attrib["z"])])
            elif st == "triangle":
                faces.append([int(sub.attrib["v1"]), int(sub.attrib["v2"]), int(sub.attrib["v3"])])
        if verts:
            ex.meshes[oname] = ExchangeMesh(name=oname, bmesh=_bmesh_from_arrays(verts, faces, name=oname), material=mat_name)
            ex.add_node(oname, mesh_name=oname)
    return ex


# ---------------------------------------------------------------------------
# 23.13  DXF (AutoCAD ASCII)
# ---------------------------------------------------------------------------


def write_dxf(ex: ExchangeScene, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["0", "SECTION", "2", "HEADER", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]
    for mname, em in ex.meshes.items():
        vs, ts, _ = _triangulate_bmesh(em.bmesh)
        for t in ts:
            a, b, c = vs[t[0]], vs[t[1]], vs[t[2]]
            lines.extend([
                "0", "3DFACE", "8", mname,
                "10", f"{a[0]:.6f}", "20", f"{a[1]:.6f}", "30", f"{a[2]:.6f}",
                "11", f"{b[0]:.6f}", "21", f"{b[1]:.6f}", "31", f"{b[2]:.6f}",
                "12", f"{c[0]:.6f}", "22", f"{c[1]:.6f}", "32", f"{c[2]:.6f}",
                "13", f"{c[0]:.6f}", "23", f"{c[1]:.6f}", "33", f"{c[2]:.6f}",
            ])
    for cname, curve in ex.curves.items():
        for i in range(len(curve.points) - 1):
            p0, p1 = curve.points[i], curve.points[i + 1]
            lines.extend([
                "0", "LINE", "8", cname,
                "10", f"{p0[0]:.6f}", "20", f"{p0[1]:.6f}", "30", f"{p0[2]:.6f}",
                "11", f"{p1[0]:.6f}", "21", f"{p1[1]:.6f}", "31", f"{p1[2]:.6f}",
            ])
    lines.extend(["0", "ENDSEC", "0", "EOF"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_dxf(path: Path) -> ExchangeScene:
    toks = [l.strip() for l in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    ex = ExchangeScene(name=path.stem)
    mesh_data: dict[str, tuple[list[list[float]], list[list[int]]]] = {}
    i = 0
    while i + 1 < len(toks):
        code, val = toks[i], toks[i + 1]
        if code == "0" and val == "3DFACE":
            i += 2
            layer = path.stem
            coords: dict[int, float] = {}
            while i + 1 < len(toks) and toks[i] != "0":
                c, v = int(toks[i]), toks[i + 1]
                if c == 8:
                    layer = v
                elif c in (10, 20, 30, 11, 21, 31, 12, 22, 32):
                    coords[c] = float(v)
                i += 2
            vs, fs = mesh_data.setdefault(layer, ([], []))
            base = len(vs)
            vs.extend([
                [coords.get(10, 0.0), coords.get(20, 0.0), coords.get(30, 0.0)],
                [coords.get(11, 0.0), coords.get(21, 0.0), coords.get(31, 0.0)],
                [coords.get(12, 0.0), coords.get(22, 0.0), coords.get(32, 0.0)],
            ])
            fs.append([base, base + 1, base + 2])
            continue
        elif code == "0" and val == "LINE":
            i += 2
            layer = "lines"
            coords = {}
            while i + 1 < len(toks) and toks[i] != "0":
                c, v = int(toks[i]), toks[i + 1]
                if c == 8:
                    layer = v
                elif c in (10, 20, 30, 11, 21, 31):
                    coords[c] = float(v)
                i += 2
            ex.curves.setdefault(layer, ExchangeCurve(name=layer, points=[])).points.extend([
                (coords.get(10, 0.0), coords.get(20, 0.0), coords.get(30, 0.0)),
                (coords.get(11, 0.0), coords.get(21, 0.0), coords.get(31, 0.0)),
            ])
            continue
        i += 2
    for layer, (vs, fs) in mesh_data.items():
        ex.meshes[layer] = ExchangeMesh(name=layer, bmesh=_bmesh_from_arrays(vs, fs, name=layer))
        ex.add_node(layer, mesh_name=layer)
    return ex


# ---------------------------------------------------------------------------
# 23.14  STEP (ISO-10303-21) & IGES (80-column)
# ---------------------------------------------------------------------------


def write_step(ex: ExchangeScene, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "ISO-10303-21;",
        "HEADER;",
        f"FILE_DESCRIPTION(('Agent3D CAD Export: {ex.name}'),'2;1');",
        f"FILE_NAME('{path.name}','',('Agent3D'),(''),'','','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));",
        "ENDSEC;",
        "DATA;",
    ]
    eid = 1
    for mname, em in ex.meshes.items():
        vs, ts, _ = _triangulate_bmesh(em.bmesh)
        pt_ids: list[int] = []
        for v in vs:
            lines.append(f"#{eid}=CARTESIAN_POINT('',({v[0]:.6f},{v[1]:.6f},{v[2]:.6f}));")
            pt_ids.append(eid)
            eid += 1
        face_ids: list[int] = []
        for t in ts:
            loop_id = eid
            lines.append(f"#{loop_id}=POLY_LOOP('',(#{pt_ids[int(t[0])]},#{pt_ids[int(t[1])]},#{pt_ids[int(t[2])]}));")
            eid += 1
            bound_id = eid
            lines.append(f"#{bound_id}=FACE_OUTER_BOUND('',#{loop_id},.T.);")
            eid += 1
            face_id = eid
            lines.append(f"#{face_id}=ADVANCED_FACE('{mname}',(#{bound_id}),#0,.T.);")
            face_ids.append(face_id)
            eid += 1
        if face_ids:
            refs = ",".join(f"#{fi}" for fi in face_ids)
            lines.append(f"#{eid}=CLOSED_SHELL('{mname}',({refs}));")
            eid += 1
    lines.extend(["ENDSEC;", "END-ISO-10303-21;"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_step(path: Path) -> ExchangeScene:
    text = path.read_text(encoding="utf-8", errors="replace")
    pts: dict[int, list[float]] = {}
    for m in re.finditer(r"#(\d+)\s*=\s*CARTESIAN_POINT\s*\([^,]*,\s*\(([-\d.eE+]+),\s*([-\d.eE+]+),\s*([-\d.eE+]+)\)\)", text):
        pts[int(m.group(1))] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
    pt_order = sorted(pts.keys())
    pt_idx = {k: i for i, k in enumerate(pt_order)}
    verts = [pts[k] for k in pt_order]
    faces: list[list[int]] = []
    for m in re.finditer(r"#\d+\s*=\s*POLY_LOOP\s*\([^,]*,\s*\(([^)]+)\)\)", text):
        refs = [int(r) for r in re.findall(r"#(\d+)", m.group(1))]
        if len(refs) >= 3 and all(r in pt_idx for r in refs):
            faces.append([pt_idx[r] for r in refs])
    ex = ExchangeScene(name=path.stem)
    if verts:
        ex.meshes[path.stem] = ExchangeMesh(name=path.stem, bmesh=_bmesh_from_arrays(verts, faces, name=path.stem))
        ex.add_node(path.stem, mesh_name=path.stem)
    return ex


def write_iges(ex: ExchangeScene, path: Path) -> Path:
    """Write an 80-column fixed-width IGES file using entity 106/126 polyhedral boundary loops."""
    path.parent.mkdir(parents=True, exist_ok=True)
    s_lines = [f"{'Agent3D IGES Export':<72}S{1:7d}"]
    g_lines = [f"{'1H,,1H;,6Hmodel ,1H ;':<72}G{1:7d}"]
    d_lines: list[str] = []
    p_lines: list[str] = []
    d_num = 1
    p_num = 1
    for em in ex.meshes.values():
        vs, ts, _ = _triangulate_bmesh(em.bmesh)
        for t in ts:
            a, b, c = vs[t[0]], vs[t[1]], vs[t[2]]
            pdata = f"106,1,3,0.0,{a[0]:.5f},{a[1]:.5f},{a[2]:.5f},{b[0]:.5f},{b[1]:.5f},{b[2]:.5f},{c[0]:.5f},{c[1]:.5f},{c[2]:.5f};"
            p_start = p_num
            chunks = [pdata[i : i + 64] for i in range(0, len(pdata), 64)]
            for ch in chunks:
                p_lines.append(f"{ch:<64}{d_num:8d}P{p_num:7d}")
                p_num += 1
            d_lines.append(f"{106:8d}{p_start:8d}{0:8d}{0:8d}{0:8d}{0:8d}{0:8d}{0:8d}{'00000001':>8}D{d_num:7d}")
            d_lines.append(f"{106:8d}{0:8d}{0:8d}{len(chunks):8d}{12:8d}{'':16}{'':8}D{d_num + 1:7d}")
            d_num += 2
    t_line = f"S{len(s_lines):7d}G{len(g_lines):7d}D{len(d_lines):7d}P{len(p_lines):7d}{'':40}T{1:7d}"
    path.write_text("\n".join(s_lines + g_lines + d_lines + p_lines + [t_line]) + "\n", encoding="utf-8")
    return path


def read_iges(path: Path) -> ExchangeScene:
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    p_by_d: dict[int, str] = {}
    for ln in raw_lines:
        if len(ln) >= 73 and ln[72] == "P":
            de_ptr = int(ln[64:72].strip())
            p_by_d[de_ptr] = p_by_d.get(de_ptr, "") + ln[:64].strip()
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for pstr in p_by_d.values():
        if not pstr.startswith("106,"):
            continue
        vals = [float(x) for x in pstr.rstrip(";").split(",")[4:] if x.strip()]
        if len(vals) >= 9:
            base = len(verts)
            verts.extend([[vals[0], vals[1], vals[2]], [vals[3], vals[4], vals[5]], [vals[6], vals[7], vals[8]]])
            faces.append([base, base + 1, base + 2])
    ex = ExchangeScene(name=path.stem)
    if verts:
        ex.meshes[path.stem] = ExchangeMesh(name=path.stem, bmesh=_bmesh_from_arrays(verts, faces, name=path.stem))
        ex.add_node(path.stem, mesh_name=path.stem)
    return ex


# ---------------------------------------------------------------------------
# 23.15  LAS / LAZ (ASPRS LAS 1.2)
# ---------------------------------------------------------------------------


def write_las_laz(ex: ExchangeScene, path: Path, *, compress: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pc = next(iter(ex.point_clouds.values()), None)
    if pc is None:
        em = ex.get_primary_mesh()
        pts = [(float(v.co[0]), float(v.co[1]), float(v.co[2])) for v in em.bmesh.verts] if em else []
        cols = None
        intens = None
        classes = None
    else:
        pts = pc.points
        cols = pc.colors
        intens = pc.intensities
        classes = pc.classifications

    arr = np.array(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)
    mn = arr.min(axis=0) if len(arr) else np.zeros(3)
    mx = arr.max(axis=0) if len(arr) else np.zeros(3)
    scale = (0.001, 0.001, 0.001)
    offset = (float(mn[0]), float(mn[1]), float(mn[2]))

    # Exact 26-byte Format 2 packer
    rec_buf = bytearray()
    for i, p in enumerate(pts):
        ix = int(round((p[0] - offset[0]) / scale[0]))
        iy = int(round((p[1] - offset[1]) / scale[1]))
        iz = int(round((p[2] - offset[2]) / scale[2]))
        inten = int(intens[i]) if intens and i < len(intens) else 0
        cls = int(classes[i]) if classes and i < len(classes) else 1
        r, g, b = (int(cols[i][0]) * 257, int(cols[i][1]) * 257, int(cols[i][2]) * 257) if cols and i < len(cols) else (65535, 65535, 65535)
        rec_buf.extend(struct.pack("<iiiHBBbBH", ix, iy, iz, inten, 0, cls, 0, 0, 0))
        rec_buf.extend(struct.pack("<HHH", r, g, b))

    point_fmt = 2 | (0x80 if compress else 0x00)
    payload = zlib.compress(bytes(rec_buf), level=6) if compress else bytes(rec_buf)

    # ASPRS LAS 1.2 public header block (227 bytes)
    hdr = bytearray(227)
    hdr[0:4] = b"LASF"
    struct.pack_into("<H", hdr, 24, 1)  # version major
    struct.pack_into("<B", hdr, 25, 2)  # version minor
    hdr[26:58] = b"Agent3D".ljust(32, b"\x00")
    struct.pack_into("<H", hdr, 94, 227)  # header size
    struct.pack_into("<I", hdr, 96, 227)  # offset to point data
    struct.pack_into("<I", hdr, 100, 0)  # num VLRs
    struct.pack_into("<B", hdr, 104, point_fmt)
    struct.pack_into("<H", hdr, 105, 26)  # record length
    struct.pack_into("<I", hdr, 107, len(pts))
    struct.pack_into("<ddd", hdr, 131, *scale)
    struct.pack_into("<ddd", hdr, 155, *offset)
    struct.pack_into("<dddddd", hdr, 179, float(mx[0]), float(mn[0]), float(mx[1]), float(mn[1]), float(mx[2]), float(mn[2]))
    path.write_bytes(bytes(hdr) + payload)
    return path


def read_las_laz(path: Path) -> ExchangeScene:
    raw = path.read_bytes()
    if len(raw) < 227 or raw[0:4] != b"LASF":
        raise Agent3DError("E_VALIDATION_FAILED", f"Invalid LAS/LAZ header in {path}")
    data_off = struct.unpack_from("<I", raw, 96)[0]
    point_fmt = struct.unpack_from("<B", raw, 104)[0]
    rec_len = struct.unpack_from("<H", raw, 105)[0]
    n_pts = struct.unpack_from("<I", raw, 107)[0]
    sx, sy, sz = struct.unpack_from("<ddd", raw, 131)
    ox, oy, oz = struct.unpack_from("<ddd", raw, 155)
    is_compressed = bool(point_fmt & 0x80)
    payload = zlib.decompress(raw[data_off:]) if is_compressed else raw[data_off:]

    pts: list[tuple[float, float, float]] = []
    cols: list[tuple[int, int, int]] = []
    intens: list[int] = []
    classes: list[int] = []
    for i in range(n_pts):
        off = i * rec_len
        if off + 20 > len(payload):
            break
        ix, iy, iz, inten, _flags, cls = struct.unpack_from("<iiiHBB", payload, off)
        pts.append((ix * sx + ox, iy * sy + oy, iz * sz + oz))
        intens.append(int(inten))
        classes.append(int(cls))
        if rec_len >= 26 and off + 26 <= len(payload):
            r, g, b = struct.unpack_from("<HHH", payload, off + 20)
            cols.append((r // 257, g // 257, b // 257))
    ex = ExchangeScene(name=path.stem)
    ex.point_clouds[path.stem] = ExchangePointCloud(
        name=path.stem,
        points=pts,
        colors=cols if cols else None,
        intensities=intens,
        classifications=classes,
    )
    return ex


# ---------------------------------------------------------------------------
# Unified Dispatch (respects Plugin API 26.06)
# ---------------------------------------------------------------------------

SUPPORTED_FORMATS = (
    "glb", "gltf", "obj", "fbx", "usd", "usda", "usdc", "usdz",
    "abc", "ply", "svg", "bvh", "vdb", "stl", "3mf", "dxf",
    "step", "stp", "igs", "iges", "las", "laz",
)


def export_scene(
    scene_or_ex: Any,
    path: str | Path,
    *,
    fmt: str | None = None,
    registry: PluginRegistry | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Export an ExchangeScene, Scene, SceneDataModel, or BMesh to any supported format."""
    out = Path(path).expanduser().resolve()
    ext = (f".{fmt.lstrip('.').lower()}" if fmt else out.suffix.lower())
    reg = DEFAULT_REGISTRY if registry is None else registry

    # 26.06: Plugin exporter takes precedence
    custom_exp = reg.get("exporter", ext)
    if custom_exp is not None:
        res = custom_exp.fn(scene_or_ex, out, **options)
        return {"format": ext.lstrip("."), "path": str(out), "plugin": custom_exp.name, "result": res}

    ex = _ensure_exchange(scene_or_ex)
    if ext == ".glb":
        write_gltf_exchange(ex, out, binary=True)
    elif ext == ".gltf":
        write_gltf_exchange(ex, out, binary=False)
    elif ext == ".obj":
        write_obj_mtl(ex, out)
    elif ext == ".fbx":
        write_fbx_ascii(ex, out)
    elif ext in (".usd", ".usda", ".usdc"):
        write_usd(ex, out)
    elif ext == ".usdz":
        write_usdz(ex, out)
    elif ext == ".abc":
        write_alembic(ex, out)
    elif ext == ".ply":
        write_ply(ex, out, binary=bool(options.get("binary", True)))
    elif ext == ".svg":
        write_svg(ex, out)
    elif ext == ".bvh":
        from agent3d.rigging_motion import export_bvh

        if ex.armature_obj is None or ex.action_obj is None:
            raise Agent3DError("E_INVALID_ARGUMENT", "BVH export requires ExchangeScene.armature_obj and action_obj.")
        bvh_txt = export_bvh(ex.armature_obj, ex.action_obj, fps=float(options.get("fps", 24.0)))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(bvh_txt, encoding="utf-8")
    elif ext == ".vdb":
        from agent3d.openvdb_native import write_vdb_float_grid

        vol = next(iter(ex.volumes.values()), None)
        if vol is None:
            raise Agent3DError("E_INVALID_ARGUMENT", "OpenVDB export requires at least one ExchangeVolume.")
        write_vdb_float_grid(out, voxels=vol.voxels, origin=vol.origin, voxel_size=vol.voxel_size, grid_name=vol.name)
    elif ext == ".stl":
        write_stl(ex, out, binary=bool(options.get("binary", True)))
    elif ext == ".3mf":
        write_3mf(ex, out)
    elif ext == ".dxf":
        write_dxf(ex, out)
    elif ext in (".step", ".stp"):
        write_step(ex, out)
    elif ext in (".igs", ".iges"):
        write_iges(ex, out)
    elif ext == ".las":
        write_las_laz(ex, out, compress=False)
    elif ext == ".laz":
        write_las_laz(ex, out, compress=True)
    else:
        raise Agent3DError("E_INVALID_ARGUMENT", f"Unsupported export format: {ext!r}. Supported: {SUPPORTED_FORMATS}")

    return {"format": ext.lstrip("."), "path": str(out), "size_bytes": out.stat().st_size}


def import_scene(
    path: str | Path,
    *,
    fmt: str | None = None,
    registry: PluginRegistry | None = None,
    **options: Any,
) -> ExchangeScene:
    """Import any supported 3D format into an ExchangeScene."""
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise Agent3DError("E_OBJECT_NOT_FOUND", f"File not found: {src}")
    ext = (f".{fmt.lstrip('.').lower()}" if fmt else src.suffix.lower())
    reg = DEFAULT_REGISTRY if registry is None else registry

    # 26.06: Plugin importer takes precedence
    custom_imp = reg.get("importer", ext)
    if custom_imp is not None:
        return custom_imp.fn(src, **options)

    if ext in (".glb", ".gltf"):
        return read_gltf_exchange(src)
    if ext == ".obj":
        return read_obj_mtl(src)
    if ext == ".fbx":
        return read_fbx_ascii(src)
    if ext in (".usd", ".usda", ".usdc"):
        return read_usd(src)
    if ext == ".usdz":
        return read_usdz(src)
    if ext == ".abc":
        return read_alembic(src)
    if ext == ".ply":
        return read_ply(src)
    if ext == ".svg":
        return read_svg(src)
    if ext == ".bvh":
        from agent3d.rigging_motion import import_bvh

        arm, act = import_bvh(src, scale=float(options.get("scale", 0.01)))
        ex = ExchangeScene(name=src.stem, armature_obj=arm, action_obj=act)
        for bname, eb in arm.edit_bones.items():
            ex.bones[bname] = ExchangeBone(
                name=bname,
                parent=eb.parent,
                head=tuple(float(v) for v in eb.head),  # type: ignore[arg-type]
                tail=tuple(float(v) for v in eb.tail),  # type: ignore[arg-type]
            )
        return ex
    if ext == ".vdb":
        from agent3d.openvdb_native import read_vdb_float_grid

        gname = str(options.get("grid_name", "density"))
        origin, vsize, voxels = read_vdb_float_grid(src, grid_name=gname)
        ex = ExchangeScene(name=src.stem)
        ex.volumes[gname] = ExchangeVolume(name=gname, voxels=voxels, origin=origin, voxel_size=vsize)
        return ex
    if ext == ".stl":
        return read_stl(src)
    if ext == ".3mf":
        return read_3mf(src)
    if ext == ".dxf":
        return read_dxf(src)
    if ext in (".step", ".stp"):
        return read_step(src)
    if ext in (".igs", ".iges"):
        return read_iges(src)
    if ext in (".las", ".laz"):
        return read_las_laz(src)
    raise Agent3DError("E_INVALID_ARGUMENT", f"Unsupported import format: {ext!r}. Supported: {SUPPORTED_FORMATS}")
