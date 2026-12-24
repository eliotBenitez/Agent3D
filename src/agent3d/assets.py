"""Curated procedural studio & scene asset library for mode=solid."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from agent3d.desk import require
from agent3d.graph import check_id

ASSET_LIBRARY: dict[str, dict[str, Any]] = {
    "pedestal_round": {
        "title": "Круглый постамент",
        "category": "studio",
        "description": "Цилиндрический выставочный постамент с фасками",
        "default_material": {"preset": "marble"},
        "build": lambda: {
            "shape": ["cylinder", 0.22, 0.36],
            "ops": [
                {"op": "bevel", "edges": "top_rim", "width": 0.01, "segments": 4},
                {"op": "bevel", "edges": "bottom_rim", "width": 0.006, "segments": 3},
            ],
            "group": "assets",
        },
    },
    "display_plinth": {
        "title": "Прямоугольный плинт",
        "category": "studio",
        "description": "Прямоугольный блок-подставка со скруглёнными рёбрами",
        "default_material": {"preset": "concrete"},
        "build": lambda: {
            "shape": ["box", 0.38, 0.28, 0.12],
            "ops": [
                {"op": "bevel", "edges": "vertical", "width": 0.012, "segments": 4},
                {"op": "bevel", "edges": "top_rim", "width": 0.006, "segments": 3},
            ],
            "group": "assets",
        },
    },
    "studio_backdrop": {
        "title": "Студийный задник",
        "category": "studio",
        "description": "L-образный циклорамный задник для предметной съёмки",
        "default_material": {"preset": "matte_plastic", "color": "#dce2e8"},
        "build": lambda: {
            "shape": ["box", 1.2, 0.8, 0.02],
            "ops": [
                {
                    "op": "add",
                    "shape": ["box", 1.2, 0.02, 0.7],
                    "at": [0.0, 0.39, 0.34],
                },
            ],
            "group": "assets",
        },
    },
    "crate_beveled": {
        "title": "Ящик с фаской",
        "category": "props",
        "description": "Стильный студийный куб с фасками на всех рёбрах",
        "default_material": {"preset": "walnut"},
        "build": lambda: {
            "shape": ["box", 0.24, 0.24, 0.24],
            "ops": [
                {"op": "bevel", "edges": "all", "width": 0.014, "segments": 3},
            ],
            "group": "assets",
        },
    },
    "hex_tile": {
        "title": "Шестигранная плитка",
        "category": "architecture",
        "description": "Гексагональный подиум/плитка с лёгкой фаской",
        "default_material": {"preset": "terracotta"},
        "build": lambda: {
            "shape": [
                "extrude",
                [
                    [0.18, 0.0],
                    [0.09, 0.1559],
                    [-0.09, 0.1559],
                    [-0.18, 0.0],
                    [-0.09, -0.1559],
                    [0.09, -0.1559],
                ],
                0.04,
            ],
            "ops": [
                {"op": "bevel", "edges": "top_rim", "width": 0.005, "segments": 2},
            ],
            "group": "assets",
        },
    },
    "arch_frame": {
        "title": "Арочная рамка",
        "category": "architecture",
        "description": "Прямоугольная рама с круглым сквозным вырезом",
        "default_material": {"preset": "brass"},
        "build": lambda: {
            "shape": ["box", 0.42, 0.08, 0.36],
            "ops": [
                {
                    "op": "cut",
                    "shape": ["cylinder", 0.11, 0.14],
                    "rotate": [90, 0, 0],
                    "at": [0.0, 0.0, 0.0],
                },
                {"op": "bevel", "edges": "vertical", "width": 0.008, "segments": 3},
            ],
            "group": "assets",
        },
    },
    "lamp_spot": {
        "title": "Корпус прожектора",
        "category": "studio",
        "description": "Конический прожектор со встроенной полостью линзы",
        "default_material": {"preset": "anodized_black"},
        "build": lambda: {
            "shape": ["cone", 0.09, 0.055, 0.16],
            "ops": [
                {
                    "op": "cut",
                    "shape": ["cylinder", 0.072, 0.04],
                    "at": [0.0, 0.0, -0.07],
                },
                {"op": "bevel", "edges": "top_rim", "width": 0.005, "segments": 2},
            ],
            "group": "assets",
        },
    },
    "gear_blank": {
        "title": "Кольцевая деталь",
        "category": "props",
        "description": "Полый цилиндр-фланец для технических сцен",
        "default_material": {"preset": "titanium"},
        "build": lambda: {
            "shape": ["cylinder", 0.14, 0.04],
            "ops": [
                {
                    "op": "cut",
                    "shape": ["cylinder", 0.06, 0.08],
                    "at": [0.0, 0.0, 0.0],
                },
                {
                    "op": "cut",
                    "shape": ["cylinder", 0.014, 0.08],
                    "ring": [6, 0.1],
                },
                {"op": "bevel", "edges": "top_rim", "width": 0.003, "segments": 2},
            ],
            "group": "assets",
        },
    },
}


def list_assets() -> list[dict[str, Any]]:
    """Return metadata for all reusable assets in the library."""
    return [
        {
            "id": key,
            "title": entry["title"],
            "category": entry["category"],
            "description": entry["description"],
            "default_material": deepcopy(entry["default_material"]),
        }
        for key, entry in ASSET_LIBRARY.items()
    ]


def apply_add_asset(doc: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    """Insert a curated procedural asset into a mode=solid document."""
    require(
        isinstance(data, dict) and doc.get("mode") == "solid",
        "Библиотека ассетов доступна только в режиме solid",
    )
    asset_key = data.get("asset", "")
    require(asset_key in ASSET_LIBRARY, f"Неизвестный ассет: {asset_key}")

    allowed = {"asset", "id", "at", "rotate", "scale", "material", "color", "metallic", "group"}
    require(set(data) <= allowed, "Неизвестные поля в запросе add_asset")

    spec = deepcopy(doc)
    objects = dict(spec.get("objects") or {})
    existing = set(objects) | set(spec.get("imports") or {})

    obj_id = data.get("id")
    if obj_id:
        check_id(obj_id)
        require(obj_id not in existing, f"ID уже занят: {obj_id}")
    else:
        n = 1
        obj_id = f"{asset_key}_{n}"
        while obj_id in existing:
            n += 1
            obj_id = f"{asset_key}_{n}"

    entry = ASSET_LIBRARY[asset_key]
    obj = entry["build"]()
    obj["material"] = deepcopy(entry["default_material"])

    if "scale" in data and data["scale"] is not None:
        sc = data["scale"]
        if isinstance(sc, (int, float)):
            require(sc > 0, "Масштаб должен быть положительным")
            obj["ops"].append({"op": "scale", "xyz": [float(sc), float(sc), float(sc)]})
        elif isinstance(sc, list) and len(sc) == 3 and all(isinstance(v, (int, float)) and v > 0 for v in sc):
            obj["ops"].append({"op": "scale", "xyz": [float(v) for v in sc]})
        else:
            raise ValueError("Некорректный scale для add_asset")

    if "at" in data and data["at"] is not None:
        obj["at"] = data["at"]
    if "rotate" in data and data["rotate"] is not None:
        obj["rotate"] = data["rotate"]
    if "group" in data and data["group"] is not None:
        obj["group"] = data["group"]
    if "material" in data and data["material"] is not None:
        require(isinstance(data["material"], dict), "Expected material object")
        obj["material"] = deepcopy(data["material"])
    if "color" in data and data["color"] is not None:
        obj["color"] = data["color"]
        obj["material"]["color"] = data["color"]
    if "metallic" in data and data["metallic"] is not None:
        obj["metallic"] = data["metallic"]
        obj["material"]["metallic"] = data["metallic"]

    objects[obj_id] = obj
    spec["objects"] = objects
    return spec
