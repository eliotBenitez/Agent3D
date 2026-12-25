"""Optional Cycles reference render. Run Blender in background with -- GLB HDR PNG WIDTH SAMPLES."""

import sys

import bpy
from mathutils import Vector

glb, hdri, output, width, spp, *args = sys.argv[sys.argv.index("--") + 1 :]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = int(spp)
s.cycles.use_denoising = True
s.cycles.max_bounces = 7
s.cycles.transparent_max_bounces = 96
s.cycles.volume_bounces = 0
s.render.resolution_x = int(width)
s.render.resolution_y = int(width) * 5 // 8
s.render.resolution_percentage = 100
s.render.filepath = output
s.view_settings.view_transform = "AgX"
s.view_settings.look = "AgX - Medium High Contrast"
s.view_settings.exposure = 0.08
s.world = bpy.data.worlds.new("Overcast woodland")
s.world.use_nodes = True
world = s.world.node_tree
sky = world.nodes.new("ShaderNodeTexEnvironment")
sky.image = bpy.data.images.load(hdri)
bg = world.nodes.get("Background")
bg.inputs["Strength"].default_value = 1.28
world.links.new(sky.outputs[0], bg.inputs[0])
views = {
    "lake": ((10, -19, 2.1), (0, 0, 3.54), 37, 20.7),
    "dock": ((-1.04, -11.44, 1.20), (-0.74, -7.2, 0.53), 44, 2.72),
    "deck": ((3.68, -4.65, 2.56), (2.03, -1.35, 2.02), 39, 3.58),
    "bank": ((5, -5.12, 0.87), (5.15, -2.3, 0.70), 43, 2.95),
}
eye, target, lens, focus = views[args[0] if args else "lake"]
bpy.ops.object.camera_add(location=eye)
cam = s.camera = bpy.context.object
cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
cam.data.lens = lens
cam.data.dof.use_dof = True
cam.data.dof.focus_distance = focus
cam.data.dof.aperture_fstop = 3.5


def light(pos, power, size=0.25, color=(1, 0.42, 0.155)):
    bpy.ops.object.light_add(type="POINT", location=pos)
    lamp = bpy.context.object.data
    bpy.context.object.visible_glossy = False
    bpy.context.object.visible_transmission = False
    lamp.energy = power * 0.74
    lamp.color = color
    lamp.shadow_soft_size = size


bpy.ops.object.light_add(type="AREA", location=(3, -6, 13))
key = bpy.context.object
key.rotation_euler = (Vector((0, 0, 2)) - key.location).to_track_quat("-Z", "Y").to_euler()
key.data.energy = 1500
key.data.size = 11
key.data.color = (0.73, 0.85, 1)
key.visible_glossy = False
light((-0.46, 1.08, 4.54), 180)
light((1.99, 1.32, 2.84), 125)
light((-1.4, 4.94, 3.24), 220)
light((1.3, 5.08, 5.98), 230)
for pos in [(2.1, -1.53, 1.95), (-1.32, -8.84, 0.51), (0.03, -4.97, 0.51), (-3.04, -1.42, 1.5)]:
    light(pos, 12, 0.052, (1, 0.32, 0.068))
for x in [-3.31, 3.31]:
    light((x, -1.23, 2.52), 36, 0.09)
    light((x, -1.24, 3.14), 29, 0.09)
# Water: add fine wind ripples on top of the explicit wave mesh.
mat = bpy.data.materials["m_lake"]
nodes = mat.node_tree.nodes
links = mat.node_tree.links
bs = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
bs.inputs["IOR"].default_value = 1.333
noise = nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 8
noise.inputs["Detail"].default_value = 4
links.new(nodes.new("ShaderNodeTexCoord").outputs["Object"], noise.inputs["Vector"])
bump = nodes.new("ShaderNodeBump")
bump.inputs["Strength"].default_value = 0.21
bump.inputs["Distance"].default_value = 0.01
links.new(noise.outputs["Fac"], bump.inputs["Height"])
links.new(bump.outputs["Normal"], bs.inputs["Normal"])
# Local atmospheric scattering behind the house.
bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 22, 10))
fog = bpy.context.object
fog.scale = (42, 18, 16)
mist = bpy.data.materials.new("Lake mist")
mist.use_nodes = True
t = mist.node_tree
t.nodes.clear()
vol = t.nodes.new("ShaderNodeVolumeScatter")
vol.inputs["Density"].default_value = 0.051
vol.inputs["Color"].default_value = (0.7, 0.84, 1, 1)
t.links.new(vol.outputs[0], t.nodes.new("ShaderNodeOutputMaterial").inputs["Volume"])
fog.data.materials.append(mist)
bpy.ops.render.render(write_still=True)
