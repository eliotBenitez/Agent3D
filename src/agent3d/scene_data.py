"""Universal Scene Data Model (ID Data Blocks, Collections, Transforms, Libraries, Multi-Scene).

Implements Section 3 (03.01 - 03.25) and Section 33 (33.01 - 33.04) architecture:
separating the editable scene representation (Data Blocks, BMesh, curves, collections,
dependencies, custom properties) from the evaluated render/export representation (GLB).
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator

import numpy as np
from scipy.spatial.transform import Rotation

from agent3d.bmesh import BMesh
from agent3d.errors import Agent3DError

if TYPE_CHECKING:
    from agent3d.depsgraph import DependencyGraph


class Vec3Proxy:
    """Mutable 3D vector proxy supporting ``obj.location.z += 0.1`` and indexing."""

    def __init__(self, values: Iterable[float], on_change: Callable[[], None] | None = None) -> None:
        arr = [float(v) for v in values]
        if len(arr) != 3:
            raise ValueError(f"Expected 3 floats, got {len(arr)}")
        self._v = arr
        self._on_change = on_change

    def _notify(self) -> None:
        if self._on_change is not None:
            self._on_change()

    @property
    def x(self) -> float:
        return self._v[0]

    @x.setter
    def x(self, val: float) -> None:
        self._v[0] = float(val)
        self._notify()

    @property
    def y(self) -> float:
        return self._v[1]

    @y.setter
    def y(self, val: float) -> None:
        self._v[1] = float(val)
        self._notify()

    @property
    def z(self) -> float:
        return self._v[2]

    @z.setter
    def z(self, val: float) -> None:
        self._v[2] = float(val)
        self._notify()

    def set(self, values: Iterable[float]) -> None:
        arr = [float(v) for v in values]
        if len(arr) != 3:
            raise ValueError(f"Expected 3 floats, got {len(arr)}")
        self._v[:] = arr
        self._notify()

    def to_list(self) -> list[float]:
        return list(self._v)

    def to_numpy(self) -> np.ndarray:
        return np.array(self._v, dtype=np.float64)

    def __getitem__(self, idx: int) -> float:
        return self._v[idx]

    def __setitem__(self, idx: int, val: float) -> None:
        self._v[idx] = float(val)
        self._notify()

    def __iter__(self) -> Iterator[float]:
        return iter(self._v)

    def __len__(self) -> int:
        return 3

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Vec3Proxy):
            return self._v == other._v
        if isinstance(other, (list, tuple)) and len(other) == 3:
            return all(abs(self._v[i] - float(other[i])) < 1e-9 for i in range(3))
        return False

    def __repr__(self) -> str:
        return f"Vec3({self._v[0]:.4g}, {self._v[1]:.4g}, {self._v[2]:.4g})"


class DataBlock:
    """Base ID Data Block (analogous to bpy.types.ID) with shared ownership & custom properties."""

    block_type: str = "id"

    def __init__(self, name: str, *, library: str | None = None, custom_properties: dict[str, Any] | None = None) -> None:
        self.name = str(name)
        self.library = library
        self.custom_properties: dict[str, Any] = dict(custom_properties or {})
        self._on_dirty: Callable[[str, str], None] | None = None

    def __getitem__(self, key: str) -> Any:
        return self.custom_properties[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.custom_properties[key] = value
        self._mark_dirty("PARAMETERS", f"custom_property:{key}")

    def _mark_dirty(self, component: str, reason: str) -> None:
        if self._on_dirty is not None:
            self._on_dirty(component, reason)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "block_type": self.block_type,
            "library": self.library,
            "custom_properties": deepcopy(self.custom_properties),
        }


class MeshData(DataBlock):
    block_type = "mesh"

    def __init__(self, name: str, *, bmesh: BMesh | None = None, shape: list[Any] | None = None, **kw: Any) -> None:
        super().__init__(name, **kw)
        self.bmesh = bmesh
        self.shape = list(shape) if shape is not None else None

    def copy(self, new_name: str) -> "MeshData":
        bm_copy = BMesh.from_dict(self.bmesh.to_dict()) if self.bmesh is not None else None
        return MeshData(new_name, bmesh=bm_copy, shape=deepcopy(self.shape), custom_properties=deepcopy(self.custom_properties))

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["shape"] = deepcopy(self.shape)
        d["bmesh"] = self.bmesh.to_dict() if self.bmesh is not None else None
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MeshData":
        bm = BMesh.from_dict(d["bmesh"]) if d.get("bmesh") else None
        return cls(d["name"], bmesh=bm, shape=d.get("shape"), library=d.get("library"), custom_properties=d.get("custom_properties"))


class MaterialData(DataBlock):
    block_type = "material"

    def __init__(self, name: str, *, preset: str | None = None, fields: dict[str, Any] | None = None, shader_graph: dict[str, Any] | None = None, **kw: Any) -> None:
        super().__init__(name, **kw)
        self.preset = preset
        self.fields: dict[str, Any] = dict(fields or {})
        self.shader_graph = deepcopy(shader_graph)

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"preset": self.preset, "fields": deepcopy(self.fields), "shader_graph": deepcopy(self.shader_graph)})
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MaterialData":
        return cls(d["name"], preset=d.get("preset"), fields=d.get("fields"), shader_graph=d.get("shader_graph"), library=d.get("library"), custom_properties=d.get("custom_properties"))


class TextureData(DataBlock):
    block_type = "texture"

    def __init__(self, name: str, *, kind: str = "image", image_name: str | None = None, params: dict[str, Any] | None = None, **kw: Any) -> None:
        super().__init__(name, **kw)
        self.kind = kind
        self.image_name = image_name
        self.params: dict[str, Any] = dict(params or {})

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"kind": self.kind, "image_name": self.image_name, "params": deepcopy(self.params)})
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TextureData":
        return cls(d["name"], kind=d.get("kind", "image"), image_name=d.get("image_name"), params=d.get("params"), library=d.get("library"), custom_properties=d.get("custom_properties"))


class ImageData(DataBlock):
    block_type = "image"

    def __init__(self, name: str, *, path: str | None = None, width: int = 0, height: int = 0, colorspace: str = "sRGB", **kw: Any) -> None:
        super().__init__(name, **kw)
        self.path = path
        self.width = int(width)
        self.height = int(height)
        self.colorspace = colorspace

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"path": self.path, "width": self.width, "height": self.height, "colorspace": self.colorspace})
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ImageData":
        return cls(d["name"], path=d.get("path"), width=d.get("width", 0), height=d.get("height", 0), colorspace=d.get("colorspace", "sRGB"), library=d.get("library"), custom_properties=d.get("custom_properties"))


class CameraData(DataBlock):
    block_type = "camera"

    def __init__(self, name: str, *, at: Iterable[float] = (2.0, -2.0, 1.5), look: Iterable[float] = (0.0, 0.0, 0.0), fov: float = 45.0, clip_near: float = 0.05, clip_far: float = 1000.0, **kw: Any) -> None:
        super().__init__(name, **kw)
        self.at = Vec3Proxy(at, lambda: self._mark_dirty("TRANSFORM", "camera.at"))
        self.look = Vec3Proxy(look, lambda: self._mark_dirty("TRANSFORM", "camera.look"))
        self.fov = float(fov)
        self.clip_near = float(clip_near)
        self.clip_far = float(clip_far)

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"at": self.at.to_list(), "look": self.look.to_list(), "fov": self.fov, "clip_near": self.clip_near, "clip_far": self.clip_far})
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CameraData":
        return cls(d["name"], at=d.get("at", [2, -2, 1.5]), look=d.get("look", [0, 0, 0]), fov=d.get("fov", 45.0), clip_near=d.get("clip_near", 0.05), clip_far=d.get("clip_far", 1000.0), library=d.get("library"), custom_properties=d.get("custom_properties"))


class LightData(DataBlock):
    block_type = "light"

    def __init__(self, name: str, *, kind: str = "point", at: Iterable[float] = (0.0, 0.0, 3.0), power: float = 100.0, color: str = "#ffffff", radius: float = 0.1, **kw: Any) -> None:
        super().__init__(name, **kw)
        self.kind = kind
        self.at = Vec3Proxy(at, lambda: self._mark_dirty("LIGHTING", "light.at"))
        self._power = float(power)
        self.color = color
        self.radius = float(radius)

    @property
    def power(self) -> float:
        return self._power

    @power.setter
    def power(self, val: float) -> None:
        self._power = float(val)
        self._mark_dirty("LIGHTING", "light.power")

    @property
    def energy(self) -> float:
        return self._power

    @energy.setter
    def energy(self, val: float) -> None:
        self.power = val

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"kind": self.kind, "at": self.at.to_list(), "power": self._power, "color": self.color, "radius": self.radius})
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LightData":
        return cls(d["name"], kind=d.get("kind", "point"), at=d.get("at", [0, 0, 3]), power=d.get("power", 100.0), color=d.get("color", "#ffffff"), radius=d.get("radius", 0.1), library=d.get("library"), custom_properties=d.get("custom_properties"))


class CurveData(DataBlock):
    block_type = "curve"

    def __init__(self, name: str, *, splines: list[dict[str, Any]] | None = None, bevel_depth: float = 0.0, resolution: int = 16, **kw: Any) -> None:
        super().__init__(name, **kw)
        self.splines: list[dict[str, Any]] = deepcopy(splines or [])
        self.bevel_depth = float(bevel_depth)
        self.resolution = int(resolution)

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"splines": deepcopy(self.splines), "bevel_depth": self.bevel_depth, "resolution": self.resolution})
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CurveData":
        return cls(d["name"], splines=d.get("splines"), bevel_depth=d.get("bevel_depth", 0.0), resolution=d.get("resolution", 16), library=d.get("library"), custom_properties=d.get("custom_properties"))


class ArmatureData(DataBlock):
    block_type = "armature"

    def __init__(self, name: str, *, bones: list[dict[str, Any]] | None = None, armature: Any = None, **kw: Any) -> None:
        super().__init__(name, **kw)
        self.armature = armature
        if armature is not None and bones is None:
            self.bones: list[dict[str, Any]] = [eb.to_dict() for eb in armature.edit_bones.values()]
        else:
            self.bones = deepcopy(bones or [])

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["bones"] = [eb.to_dict() for eb in self.armature.edit_bones.values()] if self.armature is not None else deepcopy(self.bones)
        d["armature"] = self.armature.to_dict() if self.armature is not None else None
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ArmatureData":
        arm = None
        if d.get("armature"):
            from agent3d.rigging_armature import Armature

            arm = Armature.from_dict(d["armature"])
        return cls(
            d["name"],
            bones=d.get("bones"),
            armature=arm,
            library=d.get("library"),
            custom_properties=d.get("custom_properties"),
        )


class ActionData(DataBlock):
    block_type = "action"

    def __init__(self, name: str, *, fcurves: list[dict[str, Any]] | None = None, fps: int = 24, **kw: Any) -> None:
        super().__init__(name, **kw)
        self.fcurves: list[dict[str, Any]] = deepcopy(fcurves or [])
        self.fps = int(fps)

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"fcurves": deepcopy(self.fcurves), "fps": self.fps})
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ActionData":
        return cls(d["name"], fcurves=d.get("fcurves"), fps=d.get("fps", 24), library=d.get("library"), custom_properties=d.get("custom_properties"))


class NodeGroupData(DataBlock):
    block_type = "node_group"

    def __init__(self, name: str, *, kind: str = "geometry", inputs: list[dict[str, Any]] | None = None, outputs: list[dict[str, Any]] | None = None, nodes: dict[str, Any] | None = None, **kw: Any) -> None:
        super().__init__(name, **kw)
        self.kind = kind
        self.inputs = deepcopy(inputs or [])
        self.outputs = deepcopy(outputs or [])
        self.nodes = deepcopy(nodes or {})

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"kind": self.kind, "inputs": deepcopy(self.inputs), "outputs": deepcopy(self.outputs), "nodes": deepcopy(self.nodes)})
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "NodeGroupData":
        return cls(d["name"], kind=d.get("kind", "geometry"), inputs=d.get("inputs"), outputs=d.get("outputs"), nodes=d.get("nodes"), library=d.get("library"), custom_properties=d.get("custom_properties"))


class WorldData(DataBlock):
    block_type = "world"

    def __init__(self, name: str = "World", *, sky: str = "studio", background_color: str = "#1a1f28", exposure: float = 0.0, mist: dict[str, Any] | None = None, **kw: Any) -> None:
        super().__init__(name, **kw)
        self.sky = sky
        self.background_color = background_color
        self.exposure = float(exposure)
        self.mist = deepcopy(mist or {})

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"sky": self.sky, "background_color": self.background_color, "exposure": self.exposure, "mist": deepcopy(self.mist)})
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WorldData":
        return cls(d.get("name", "World"), sky=d.get("sky", "studio"), background_color=d.get("background_color", "#1a1f28"), exposure=d.get("exposure", 0.0), mist=d.get("mist"), custom_properties=d.get("custom_properties"))


class SimulationData(DataBlock):
    block_type = "simulation"

    def __init__(self, name: str, *, kind: str = "rigid_body", gravity: Iterable[float] = (0.0, 0.0, -9.81), timestep: float = 1.0 / 240.0, config: dict[str, Any] | None = None, **kw: Any) -> None:
        super().__init__(name, **kw)
        self.kind = kind
        self.gravity = Vec3Proxy(gravity)
        self.timestep = float(timestep)
        self.config = deepcopy(config or {})

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"kind": self.kind, "gravity": self.gravity.to_list(), "timestep": self.timestep, "config": deepcopy(self.config)})
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SimulationData":
        return cls(d["name"], kind=d.get("kind", "rigid_body"), gravity=d.get("gravity", [0, 0, -9.81]), timestep=d.get("timestep", 1.0 / 240.0), config=d.get("config"), custom_properties=d.get("custom_properties"))


class RenderSettings(DataBlock):
    block_type = "render_settings"

    def __init__(self, name: str = "RenderSettings", *, engine: str = "agent3d", backend: str = "auto", size: tuple[int, int] = (800, 600), spp: int = 32, denoiser: bool = True, exr: bool = False, **kw: Any) -> None:
        super().__init__(name, **kw)
        self.engine = engine
        self.backend = backend
        self.size = (int(size[0]), int(size[1]))
        self.spp = int(spp)
        self.denoiser = bool(denoiser)
        self.exr = bool(exr)

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"engine": self.engine, "backend": self.backend, "size": list(self.size), "spp": self.spp, "denoiser": self.denoiser, "exr": self.exr})
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RenderSettings":
        sz = d.get("size", [800, 600])
        return cls(d.get("name", "RenderSettings"), engine=d.get("engine", "agent3d"), backend=d.get("backend", "auto"), size=(sz[0], sz[1]), spp=d.get("spp", 32), denoiser=d.get("denoiser", True), exr=d.get("exr", False), custom_properties=d.get("custom_properties"))


# ---------------------------------------------------------------------------
# SceneObject with Hierarchy, Spaces, Origin/Pivot, Linked Duplicate & Apply Transform
# ---------------------------------------------------------------------------


class ChildList:
    """Filtered child accessor supporting ``car.children.filter(role='wheel')``."""

    def __init__(self, children: list["SceneObject"]) -> None:
        self._children = children

    def __iter__(self) -> Iterator["SceneObject"]:
        return iter(self._children)

    def __len__(self) -> int:
        return len(self._children)

    def __getitem__(self, idx: int) -> "SceneObject":
        return self._children[idx]

    def filter(self, *, role: str | None = None, tag: str | None = None, name_contains: str | None = None) -> list["SceneObject"]:
        out = []
        for obj in self._children:
            if role is not None and obj.role != role:
                continue
            if tag is not None and tag not in obj.tags:
                continue
            if name_contains is not None and name_contains not in obj.name:
                continue
            out.append(obj)
        return out


class SceneObject(DataBlock):
    block_type = "object"

    def __init__(
        self,
        name: str,
        store: "SceneDataModel",
        *,
        data_name: str | None = None,
        data_type: str = "mesh",
        location: Iterable[float] = (0.0, 0.0, 0.0),
        rotation: Iterable[float] = (0.0, 0.0, 0.0),
        scale: Iterable[float] = (1.0, 1.0, 1.0),
        origin: Iterable[float] = (0.0, 0.0, 0.0),
        pivot: Iterable[float] = (0.0, 0.0, 0.0),
        parent_name: str | None = None,
        material_name: str | None = None,
        role: str | None = None,
        tags: Iterable[str] = (),
        modifiers: list[dict[str, Any]] | None = None,
        constraints: list[Any] | None = None,
        **kw: Any,
    ) -> None:
        from agent3d.constraints import ObjectConstraint

        super().__init__(name, **kw)
        self._store = store
        self.data_name = data_name
        self.data_type = data_type
        self.location = Vec3Proxy(location, lambda: self._notify_graph("TRANSFORM", "location"))
        self.rotation = Vec3Proxy(rotation, lambda: self._notify_graph("TRANSFORM", "rotation"))
        self.scale = Vec3Proxy(scale, lambda: self._notify_graph("TRANSFORM", "scale"))
        self.origin = Vec3Proxy(origin, lambda: self._notify_graph("TRANSFORM", "origin"))
        self.pivot = Vec3Proxy(pivot, lambda: self._notify_graph("TRANSFORM", "pivot"))
        self._parent_name: str | None = parent_name
        self._material_name: str | None = material_name
        self.role = role
        self.tags: list[str] = list(tags)
        self.modifiers: list[dict[str, Any]] = deepcopy(modifiers or [])
        self.constraints: list[ObjectConstraint] = [
            c if isinstance(c, ObjectConstraint) else ObjectConstraint.from_dict(c)
            for c in (constraints or [])
        ]

    def _notify_graph(self, component: str, reason: str) -> None:
        self._store.depsgraph.mark_dirty(self.name, component, reason=f"{self.name}.{reason}")

    @property
    def data(self) -> DataBlock | None:
        if self.data_name is None:
            return None
        table = self._store._table_for_type(self.data_type)
        return table.get(self.data_name) if table is not None else None

    @data.setter
    def data(self, block: DataBlock | None) -> None:
        self.data_name = block.name if block is not None else None
        if block is not None:
            self.data_type = block.block_type
        self._notify_graph("GEOMETRY", "data_block")

    @property
    def material(self) -> MaterialData | None:
        return self._store.materials.get(self._material_name) if self._material_name else None

    @material.setter
    def material(self, value: MaterialData | str | None) -> None:
        if isinstance(value, MaterialData):
            self._material_name = value.name
        else:
            self._material_name = value
        self._notify_graph("MATERIAL", "material")

    @property
    def parent(self) -> "SceneObject | None":
        return self._store.objects.get(self._parent_name) if self._parent_name else None

    @parent.setter
    def parent(self, parent_obj: "SceneObject | str | None") -> None:
        pname = parent_obj.name if isinstance(parent_obj, SceneObject) else parent_obj
        if pname == self.name:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Object {self.name!r} cannot parent itself")
        self._parent_name = pname
        if pname is not None:
            self._store.depsgraph.link(pname, "matrix_world", self.name, "matrix_world", component="TRANSFORM", kind="parent")
        self._notify_graph("TRANSFORM", "parent")

    @property
    def children(self) -> ChildList:
        return ChildList([o for o in self._store.objects.values() if o._parent_name == self.name])

    @property
    def matrix_local(self) -> np.ndarray:
        """4x4 local transform matrix accounting for origin and pivot (Z-up, Euler XYZ deg)."""
        m_trans = np.eye(4, dtype=np.float64)
        m_trans[:3, 3] = self.location.to_numpy()
        p = self.pivot.to_numpy()
        m_p = np.eye(4, dtype=np.float64)
        m_p[:3, 3] = p
        m_pinv = np.eye(4, dtype=np.float64)
        m_pinv[:3, 3] = -p
        m_rot = np.eye(4, dtype=np.float64)
        m_rot[:3, :3] = Rotation.from_euler("xyz", self.rotation.to_list(), degrees=True).as_matrix()
        m_scl = np.diag([self.scale.x, self.scale.y, self.scale.z, 1.0])
        m_orig = np.eye(4, dtype=np.float64)
        m_orig[:3, 3] = -self.origin.to_numpy()
        return m_trans @ m_p @ m_rot @ m_scl @ m_pinv @ m_orig

    @property
    def matrix_parent(self) -> np.ndarray:
        p = self.parent
        return p.matrix_world if p is not None else np.eye(4, dtype=np.float64)

    @property
    def matrix_world(self) -> np.ndarray:
        return self.matrix_parent @ self.matrix_local

    def transform_point(
        self,
        point: Iterable[float],
        *,
        from_space: str = "LOCAL",
        to_space: str = "WORLD",
        custom_matrix: np.ndarray | None = None,
    ) -> np.ndarray:
        """03.20: Convert a 3D point between LOCAL, WORLD, PARENT, and CUSTOM spaces."""
        pt = np.array([*list(point), 1.0], dtype=np.float64)

        def _to_world(space: str) -> np.ndarray:
            s = space.upper()
            if s == "WORLD":
                return np.eye(4, dtype=np.float64)
            if s == "LOCAL":
                return self.matrix_world
            if s == "PARENT":
                return self.matrix_parent
            if s == "CUSTOM":
                if custom_matrix is None:
                    raise Agent3DError("E_INVALID_ARGUMENT", "Provide custom_matrix for CUSTOM space")
                return np.asarray(custom_matrix, dtype=np.float64)
            raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown coordinate space: {space!r}")

        m = np.linalg.inv(_to_world(to_space)) @ _to_world(from_space)
        return (m @ pt)[:3]

    def duplicate(self, *, linked: bool = False, name: str | None = None) -> "SceneObject":
        """03.17: Linked duplicate (shared Data Block) or independent deep copy."""
        base = name or f"{self.name}_copy"
        cand = base
        idx = 1
        while cand in self._store.objects:
            cand = f"{base}_{idx}"
            idx += 1
        dname = self.data_name
        if not linked and self.data_type == "mesh" and isinstance(self.data, MeshData):
            new_mname = f"{cand}_mesh"
            mcopy = self.data.copy(new_mname)
            self._store.meshes.add(mcopy)
            dname = mcopy.name
        dup = SceneObject(
            cand,
            self._store,
            data_name=dname,
            data_type=self.data_type,
            location=self.location.to_list(),
            rotation=self.rotation.to_list(),
            scale=self.scale.to_list(),
            origin=self.origin.to_list(),
            pivot=self.pivot.to_list(),
            parent_name=self._parent_name,
            material_name=self._material_name,
            role=self.role,
            tags=list(self.tags),
            modifiers=deepcopy(self.modifiers),
            custom_properties=deepcopy(self.custom_properties),
        )
        self._store.objects.add(dup)
        if dup._parent_name:
            self._store.depsgraph.link(dup._parent_name, "matrix_world", dup.name, "matrix_world", component="TRANSFORM", kind="parent")
        return dup

    def apply_transform(self, *, location: bool = True, rotation: bool = True, scale: bool = True) -> dict[str, Any]:
        """03.22: Bake local transform into the object's mesh geometry and reset transform to identity."""
        mesh_data = self.data
        if not isinstance(mesh_data, MeshData) or mesh_data.bmesh is None:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Object {self.name!r} has no editable BMesh data to apply transforms to")
        m = np.eye(4, dtype=np.float64)
        if location:
            m[:3, 3] = self.location.to_numpy()
        if rotation:
            m[:3, :3] = Rotation.from_euler("xyz", self.rotation.to_list(), degrees=True).as_matrix()
        if scale:
            m[:3, :3] = m[:3, :3] @ np.diag(self.scale.to_list())
        for v in mesh_data.bmesh.verts:
            v.co = (m @ np.array([v.co[0], v.co[1], v.co[2], 1.0]))[:3]
        mesh_data.bmesh.recalc_normals()
        if location:
            self.location.set((0.0, 0.0, 0.0))
        if rotation:
            self.rotation.set((0.0, 0.0, 0.0))
        if scale:
            self.scale.set((1.0, 1.0, 1.0))
        self._notify_graph("GEOMETRY", "apply_transform")
        return {"applied": True, "object": self.name, "verts": len(mesh_data.bmesh.verts)}

    def evaluated(self):
        """04.08: Return the lazy-evaluated snapshot of this object from the Dependency Graph."""
        return self._store.depsgraph.evaluated_object(self.name)

    def keyframe(
        self,
        data_path: str,
        value: float | None = None,
        *,
        frame: float | None = None,
        interpolation: str = "BEZIER",
        handle_type: str = "AUTO",
        action_name: str | None = None,
        slot_id: str | None = None,
    ):
        """16.01: Insert a keyframe for any numeric property on this object (e.g. 'rotation.z')."""
        from agent3d.animation_v2 import _read_dotted

        val = float(_read_dotted(self, data_path)) if value is None else float(value)
        return self._store.animation.keyframe(
            f"object:{self.name}",
            data_path,
            val,
            frame=frame,
            interpolation=interpolation,
            handle_type=handle_type,
            action_name=action_name,
            slot_id=slot_id,
        )

    def fcurve(self, data_path: str, *, action_name: str | None = None, slot_id: str | None = None):
        """16.02: Retrieve (or create) the F-Curve for a property on this object."""
        return self._store.animation.get_fcurve(
            f"object:{self.name}",
            data_path,
            action_name=action_name,
            slot_id=slot_id,
            create=True,
        )

    def add_constraint(
        self,
        name: str,
        constraint_type: str,
        *,
        target: str | None = None,
        influence: float = 1.0,
        enabled: bool = True,
        **params: Any,
    ):
        """05.01 - 05.18: Add an ObjectConstraint to this object and mark it dirty."""
        from agent3d.constraints import ObjectConstraint

        tgt_name = target.name if hasattr(target, "name") else target
        c = ObjectConstraint(
            name=name,
            type=constraint_type,
            target=tgt_name,
            influence=influence,
            enabled=enabled,
            params=params,
        )
        self.constraints.append(c)
        if tgt_name and tgt_name in self._store.objects and tgt_name != self.name:
            # Soft link so moving target re-evaluates constrained object
            self._store.depsgraph.link(
                tgt_name, "location", self.name, "location", component="TRANSFORM", kind="constraint"
            )
        self._notify_graph("TRANSFORM", f"constraint:{name}")
        return c

    def move_constraint(self, name: str, index: int) -> list[str]:
        """05.18: Reorder a constraint within the object's evaluation stack."""
        idx = next((i for i, c in enumerate(self.constraints) if c.name == name), None)
        if idx is None:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Constraint {name!r} not found on {self.name!r}")
        c = self.constraints.pop(idx)
        clamped = max(0, min(len(self.constraints), int(index)))
        self.constraints.insert(clamped, c)
        self._notify_graph("TRANSFORM", f"reorder_constraint:{name}")
        return [item.name for item in self.constraints]

    def track_to(self, target: Any, *, name: str = "track_to", influence: float = 1.0):
        """Convenience helper adding a Track To constraint pointing at ``target``."""
        return self.add_constraint(name, "track_to", target=target, influence=influence)

    def inspect_modifier_stage(self, stage: int | str | None = None, *, quality: str = "final", frame: int = 0) -> dict[str, Any]:
        """07.40 & 07.41: Evaluate and inspect geometry after any modifier stage."""
        from agent3d.modifier_stack import evaluate_modifier_stack

        md = self.data
        if not isinstance(md, MeshData) or md.bmesh is None:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Object {self.name!r} has no editable BMesh data")
        return evaluate_modifier_stack(
            md.bmesh,
            self.modifiers,
            model=self._store,
            quality=quality,
            frame=frame,
            up_to=stage,
        )

    def bake_modifier(self, key: str) -> dict[str, Any]:
        """07.39: Independently apply and bake one modifier into the object's base BMesh."""
        from agent3d.modifier_stack import bake_modifier as _bake_mod

        return _bake_mod(self, key, model=self._store)

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "data_name": self.data_name,
                "data_type": self.data_type,
                "location": self.location.to_list(),
                "rotation": self.rotation.to_list(),
                "scale": self.scale.to_list(),
                "origin": self.origin.to_list(),
                "pivot": self.pivot.to_list(),
                "parent": self._parent_name,
                "material": self._material_name,
                "role": self.role,
                "tags": list(self.tags),
                "modifiers": deepcopy(self.modifiers),
                "constraints": [c.to_dict() for c in self.constraints],
            }
        )
        return d


# ---------------------------------------------------------------------------
# Collections (Nested Hierarchy — 03.08, 03.18)
# ---------------------------------------------------------------------------


class Collection(DataBlock):
    block_type = "collection"

    def __init__(self, name: str, store: "SceneDataModel", *, object_names: Iterable[str] = (), child_names: Iterable[str] = (), **kw: Any) -> None:
        super().__init__(name, **kw)
        self._store = store
        self._object_names: list[str] = list(object_names)
        self._child_names: list[str] = list(child_names)

    def add(self, obj: SceneObject | str) -> None:
        oname = obj.name if isinstance(obj, SceneObject) else str(obj)
        if oname not in self._object_names:
            self._object_names.append(oname)

    def remove(self, obj: SceneObject | str) -> None:
        oname = obj.name if isinstance(obj, SceneObject) else str(obj)
        if oname in self._object_names:
            self._object_names.remove(oname)

    def add_child(self, child: "Collection | str") -> None:
        cname = child.name if isinstance(child, Collection) else str(child)
        if cname == self.name:
            raise Agent3DError("E_INVALID_ARGUMENT", "Collection cannot contain itself")
        if cname not in self._child_names:
            self._child_names.append(cname)

    @property
    def objects(self) -> list[SceneObject]:
        return [self._store.objects[n] for n in self._object_names if n in self._store.objects]

    @property
    def children(self) -> list["Collection"]:
        return [self._store.collections[n] for n in self._child_names if n in self._store.collections]

    def all_objects(self) -> list[SceneObject]:
        """Recursively return all objects in this collection and nested child collections."""
        seen: dict[str, SceneObject] = {o.name: o for o in self.objects}
        for child in self.children:
            for o in child.all_objects():
                seen[o.name] = o
        return list(seen.values())

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({"objects": list(self._object_names), "children": list(self._child_names)})
        return d


# ---------------------------------------------------------------------------
# Generic DataBlock Table & SceneDataModel
# ---------------------------------------------------------------------------


class DataBlockTable:
    """Typed dictionary-like container for a Data Block category."""

    def __init__(self, factory: Callable[..., Any]) -> None:
        self._factory = factory
        self._items: dict[str, Any] = {}

    def new(self, name: str, **kwargs: Any) -> Any:
        item = self._factory(name, **kwargs)
        self._items[item.name] = item
        return item

    def add(self, item: Any) -> Any:
        self._items[item.name] = item
        return item

    def get(self, name: str, default: Any = None) -> Any:
        return self._items.get(name, default)

    def remove(self, name: str) -> None:
        self._items.pop(name, None)

    def __getitem__(self, name: str) -> Any:
        if name not in self._items:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"DataBlock not found: {name!r}")
        return self._items[name]

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def keys(self):
        return self._items.keys()

    def values(self):
        return self._items.values()

    def items(self):
        return self._items.items()


class LibraryManager:
    """03.24: Manage external Data Block libraries (link / append / reload)."""

    def __init__(self, model: "SceneDataModel") -> None:
        self._model = model
        self.linked_paths: dict[str, str] = {}

    def export_library(self, dest: str | Path) -> dict[str, Any]:
        p = Path(dest).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = self._model.to_dict()
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {"library": str(p), "meshes": len(self._model.meshes), "materials": len(self._model.materials)}

    def link(self, lib_path: str | Path, block_type: str, name: str) -> DataBlock:
        p = Path(lib_path).resolve()
        if not p.is_file():
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Library file not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        sec = f"{block_type}s" if not block_type.endswith("s") else block_type
        if block_type == "mesh":
            sec = "meshes"
        raw = (data.get(sec) or {}).get(name)
        if raw is None:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"{block_type} {name!r} not found in library {p.name}")
        raw = deepcopy(raw)
        raw["library"] = str(p)
        block = self._model._deserialize_block(block_type, raw)
        self.linked_paths[f"{block_type}:{block.name}"] = str(p)
        return block


class SceneDataModel:
    """Complete editable Scene Data Model (Sections 3, 4, 33)."""

    def __init__(self, name: str = "Scene") -> None:
        from agent3d.depsgraph import DependencyGraph

        self.name = name
        self.depsgraph: DependencyGraph = DependencyGraph(self)
        self.objects = DataBlockTable(lambda n, **kw: SceneObject(n, self, **kw))
        self.meshes = DataBlockTable(lambda n, **kw: MeshData(n, **kw))
        self.materials = DataBlockTable(lambda n, **kw: MaterialData(n, **kw))
        self.textures = DataBlockTable(lambda n, **kw: TextureData(n, **kw))
        self.images = DataBlockTable(lambda n, **kw: ImageData(n, **kw))
        self.cameras = DataBlockTable(lambda n, **kw: CameraData(n, **kw))
        self.lights = DataBlockTable(lambda n, **kw: LightData(n, **kw))
        self.collections = DataBlockTable(lambda n, **kw: Collection(n, self, **kw))
        self.curves = DataBlockTable(lambda n, **kw: CurveData(n, **kw))
        self.armatures = DataBlockTable(lambda n, **kw: ArmatureData(n, **kw))
        self.actions = DataBlockTable(lambda n, **kw: ActionData(n, **kw))
        self.node_groups = DataBlockTable(lambda n, **kw: NodeGroupData(n, **kw))
        self.simulations = DataBlockTable(lambda n, **kw: SimulationData(n, **kw))
        self.world = WorldData("World")
        self.render_settings = RenderSettings("RenderSettings")
        self.libraries = LibraryManager(self)
        self.drivers: list[Any] = []
        self.physics_state: dict[str, Any] = {}
        self._animation: Any = None
        # Ensure root collection exists
        self.collections.new("Scene Collection")

    @property
    def animation(self):
        """16.01 - 16.23: Lazy AnimationSystem attached to this SceneDataModel."""
        if self._animation is None:
            from agent3d.animation_v2 import AnimationSystem

            self._animation = AnimationSystem()
        return self._animation

    @animation.setter
    def animation(self, value: Any) -> None:
        self._animation = value

    def add_driver(
        self,
        target_type: str,
        target_name: str,
        target_path: str,
        expression: str,
        *,
        variables: dict[str, Any] | None = None,
        enabled: bool = True,
    ):
        """05.19 - 05.24: Bind a safe math driver expression to an object/light/material/modifier property."""
        from agent3d.constraints import PropertyDriver

        drv = PropertyDriver(
            target_type=target_type,
            target_name=target_name,
            target_path=target_path,
            expression=expression,
            variables=variables or {},
            enabled=enabled,
        )
        self.drivers.append(drv)
        if target_type in ("object", "modifier") and target_name in self.objects:
            comp = "TRANSFORM" if target_type == "object" else "GEOMETRY"
            self.depsgraph.mark_dirty(target_name, comp, reason=f"driver:{target_path}")
        return drv

    def _table_for_type(self, block_type: str) -> DataBlockTable | None:
        return {
            "object": self.objects,
            "mesh": self.meshes,
            "material": self.materials,
            "texture": self.textures,
            "image": self.images,
            "camera": self.cameras,
            "light": self.lights,
            "collection": self.collections,
            "curve": self.curves,
            "armature": self.armatures,
            "action": self.actions,
            "node_group": self.node_groups,
            "simulation": self.simulations,
        }.get(block_type)

    def _deserialize_block(self, block_type: str, raw: dict[str, Any]) -> DataBlock:
        cls_map = {
            "mesh": MeshData,
            "material": MaterialData,
            "texture": TextureData,
            "image": ImageData,
            "camera": CameraData,
            "light": LightData,
            "curve": CurveData,
            "armature": ArmatureData,
            "action": ActionData,
            "node_group": NodeGroupData,
            "simulation": SimulationData,
        }
        cls = cls_map.get(block_type)
        if cls is None:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Unsupported DataBlock type: {block_type!r}")
        block = cls.from_dict(raw)
        table = self._table_for_type(block_type)
        if table is not None:
            table.add(block)
        return block

    def users_of(self, block: DataBlock) -> list[SceneObject]:
        """03.16: List all objects sharing a given DataBlock."""
        if block.block_type == "material":
            return [o for o in self.objects.values() if o._material_name == block.name]
        return [o for o in self.objects.values() if o.data_type == block.block_type and o.data_name == block.name]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "objects": {k: v.to_dict() for k, v in self.objects.items()},
            "meshes": {k: v.to_dict() for k, v in self.meshes.items()},
            "materials": {k: v.to_dict() for k, v in self.materials.items()},
            "textures": {k: v.to_dict() for k, v in self.textures.items()},
            "images": {k: v.to_dict() for k, v in self.images.items()},
            "cameras": {k: v.to_dict() for k, v in self.cameras.items()},
            "lights": {k: v.to_dict() for k, v in self.lights.items()},
            "collections": {k: v.to_dict() for k, v in self.collections.items()},
            "curves": {k: v.to_dict() for k, v in self.curves.items()},
            "armatures": {k: v.to_dict() for k, v in self.armatures.items()},
            "actions": {k: v.to_dict() for k, v in self.actions.items()},
            "node_groups": {k: v.to_dict() for k, v in self.node_groups.items()},
            "simulations": {k: v.to_dict() for k, v in self.simulations.items()},
            "world": self.world.to_dict(),
            "render_settings": self.render_settings.to_dict(),
            "drivers": [d.to_dict() for d in self.drivers],
            "physics_state": deepcopy(self.physics_state),
            "animation": self._animation.to_dict() if self._animation is not None else None,
            "depsgraph": self.depsgraph.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneDataModel":
        m = cls(name=data.get("name", "Scene"))
        for btype, sec in (
            ("mesh", "meshes"),
            ("material", "materials"),
            ("texture", "textures"),
            ("image", "images"),
            ("camera", "cameras"),
            ("light", "lights"),
            ("curve", "curves"),
            ("armature", "armatures"),
            ("action", "actions"),
            ("node_group", "node_groups"),
            ("simulation", "simulations"),
        ):
            for _k, raw in (data.get(sec) or {}).items():
                m._deserialize_block(btype, raw)
        for _k, raw in (data.get("objects") or {}).items():
            m.objects.new(
                raw["name"],
                data_name=raw.get("data_name"),
                data_type=raw.get("data_type", "mesh"),
                location=raw.get("location", [0, 0, 0]),
                rotation=raw.get("rotation", [0, 0, 0]),
                scale=raw.get("scale", [1, 1, 1]),
                origin=raw.get("origin", [0, 0, 0]),
                pivot=raw.get("pivot", [0, 0, 0]),
                parent_name=raw.get("parent"),
                material_name=raw.get("material"),
                role=raw.get("role"),
                tags=raw.get("tags", []),
                modifiers=raw.get("modifiers", []),
                constraints=raw.get("constraints", []),
                library=raw.get("library"),
                custom_properties=raw.get("custom_properties"),
            )
        m.collections._items.clear()
        for _k, raw in (data.get("collections") or {}).items():
            m.collections.new(
                raw["name"],
                object_names=raw.get("objects", []),
                child_names=raw.get("children", []),
                custom_properties=raw.get("custom_properties"),
            )
        if "Scene Collection" not in m.collections:
            m.collections.new("Scene Collection")
        if data.get("world"):
            m.world = WorldData.from_dict(data["world"])
        if data.get("render_settings"):
            m.render_settings = RenderSettings.from_dict(data["render_settings"])
        if data.get("drivers"):
            from agent3d.constraints import PropertyDriver

            m.drivers = [PropertyDriver.from_dict(d) for d in data["drivers"]]
        if data.get("physics_state"):
            m.physics_state = deepcopy(data["physics_state"])
        if data.get("animation"):
            from agent3d.animation_v2 import AnimationSystem

            m._animation = AnimationSystem.from_dict(data["animation"])
        if data.get("depsgraph"):
            m.depsgraph.load_dict(data["depsgraph"])
        return m
