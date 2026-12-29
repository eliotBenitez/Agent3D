"""Rigging & Character Animation Engine v2 facade for Agent3D (Section 17: 17.01 - 17.24).

Re-exports the cohesive submodules:
- ``agent3d.rigging_armature`` (Armature, EditBone, PoseBone, BoneCollection, BoneConstraint, Bendy Bones)
- ``agent3d.rigging_skinning`` (WeightMap, Heat Diffusion Weighting, DQS/LBS, ShapeKey, CorrectiveShapeKey, PSD)
- ``agent3d.rigging_motion`` (FacialRig, LipSync, BVH I/O, Retargeting, Foot Locking, Terrain Walk, MotionLibrary)
"""

from __future__ import annotations

from agent3d.rigging_armature import (
    VALID_BONE_CONSTRAINTS,
    Armature,
    BoneCollection,
    BoneConstraint,
    EditBone,
    PoseBone,
    evaluate_bendy_bone,
)
from agent3d.rigging_motion import (
    DEFAULT_FACIAL_CHANNELS,
    FACIAL_PRESETS,
    FacialRig,
    LipSyncGenerator,
    MotionLibrary,
    apply_foot_locking,
    detect_foot_contacts,
    export_bvh,
    generate_terrain_walk,
    import_bvh,
    retarget_action,
)
from agent3d.rigging_skinning import (
    CorrectiveShapeKey,
    PoseSpaceDeformer,
    ShapeKey,
    WeightMap,
    compute_heat_diffusion_weights,
    skin_mesh_dual_quaternion,
    skin_mesh_lbs,
)

__all__ = [
    "Armature",
    "BoneCollection",
    "BoneConstraint",
    "CorrectiveShapeKey",
    "DEFAULT_FACIAL_CHANNELS",
    "EditBone",
    "FACIAL_PRESETS",
    "FacialRig",
    "LipSyncGenerator",
    "MotionLibrary",
    "PoseBone",
    "PoseSpaceDeformer",
    "ShapeKey",
    "VALID_BONE_CONSTRAINTS",
    "WeightMap",
    "apply_foot_locking",
    "compute_heat_diffusion_weights",
    "detect_foot_contacts",
    "evaluate_bendy_bone",
    "export_bvh",
    "generate_terrain_walk",
    "import_bvh",
    "retarget_action",
    "skin_mesh_dual_quaternion",
    "skin_mesh_lbs",
]
