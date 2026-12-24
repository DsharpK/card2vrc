"""Render an exported bundle as the game drew it (light bakes, no shading), to check an export.

    blender -b --python blender/preview_bundle.py -- <bundle> <outfit index> <output folder> [size]
"""
import json
import math
import re
import sys
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
bundle, outfit, output = Path(argv[0]).resolve(), int(argv[1]), Path(argv[2]).resolve()
size = int(argv[3]) if len(argv) > 3 else 1400
output.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
materials = {m["id"]: m for m in json.loads((bundle / "materials.json").read_text(encoding="utf-8"))["materials"]}
for part in ("body.glb", f"outfits/{outfit:02d}/outfit.glb"):
    bpy.ops.import_scene.gltf(filepath=str(bundle / part))

HIDE = re.compile(r"^(cf_O_namida|cf_O_gag_eye|o_tang_2)")
for obj in bpy.data.objects:
    if obj.type == "MESH" and HIDE.match(obj.name):
        obj.hide_render = True


def light_texture(material):
    best = None
    for t in material["textures"]:
        if t.get("role") == "main" and t.get("variant") == "light" and not t.get("pattern"):
            return t["file"]
        if t.get("role") == "main" and not t.get("variant"):
            best = best or t["file"]
    return best


for mat in bpy.data.materials:
    info = materials.get(mat.name) or materials.get(re.sub(r"\.\d{3}$", "", mat.name))
    if info is None:
        continue
    file = light_texture(info)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    if file is None:
        emission = nodes.new("ShaderNodeEmission")
        emission.inputs[0].default_value = (0.8, 0.2, 0.8, 1)
        links.new(emission.outputs[0], out.inputs[0])
        continue
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(bundle / file), check_existing=True)
    emission = nodes.new("ShaderNodeEmission")
    links.new(tex.outputs["Color"], emission.inputs["Color"])
    if info["blend_mode"] == "opaque":
        links.new(emission.outputs[0], out.inputs[0])
    else:
        transparent = nodes.new("ShaderNodeBsdfTransparent")
        mix = nodes.new("ShaderNodeMixShader")
        links.new(tex.outputs["Alpha"], mix.inputs[0])
        links.new(transparent.outputs[0], mix.inputs[1])
        links.new(emission.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], out.inputs[0])
        for attribute, value in (("surface_render_method", "DITHERED"), ("blend_method", "HASHED")):
            try:
                setattr(mat, attribute, value)
            except (AttributeError, TypeError):
                pass
    mat.use_backface_culling = False

scene = bpy.context.scene
for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
    try:
        scene.render.engine = engine
        break
    except TypeError:
        continue
scene.render.film_transparent = False
world = bpy.data.worlds.new("w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.10, 0.11, 0.13, 1)
scene.world = world
scene.view_settings.view_transform = "Standard"
try:
    scene.eevee.taa_render_samples = 32
except AttributeError:
    pass

low, high = Vector((1e9, 1e9, 1e9)), Vector((-1e9, -1e9, -1e9))
for obj in bpy.data.objects:
    if obj.type == "MESH" and not obj.hide_render:
        for corner in obj.bound_box:
            p = obj.matrix_world @ Vector(corner)
            low = Vector(map(min, low, p))
            high = Vector(map(max, high, p))
center = (low + high) / 2
height = high.z - low.z

camera_data = bpy.data.cameras.new("cam")
camera_data.type = "ORTHO"
camera = bpy.data.objects.new("cam", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera


def shoot(name, yaw, target_z, span, aspect=0.75):
    scene.render.resolution_y = size
    scene.render.resolution_x = int(size * aspect)
    camera_data.ortho_scale = span * max(1.0, aspect)
    if aspect < 1:
        camera_data.ortho_scale = span
    angle = math.radians(yaw)
    # The Character faces -Y in Blender after the glTF import.
    direction = Vector((math.sin(angle), -math.cos(angle), 0))
    target = Vector((center.x, center.y, target_z))
    camera.location = target + direction * 10
    camera.rotation_euler = (math.radians(90), 0, angle)
    scene.render.filepath = str(output / f"{name}.png")
    bpy.ops.render.render(write_still=True)


full = height * 1.06
shoot("front", 0, low.z + height / 2, full)
shoot("back", 180, low.z + height / 2, full)
shoot("left", 90, low.z + height / 2, full)
shoot("front_right", -35, low.z + height / 2, full)
shoot("upper", 0, low.z + height * 0.78, height * 0.5, 1.0)
print("PREVIEW_DONE", low[:], high[:])
