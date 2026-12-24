"""Write a fitted outfit as files the Unity builder (and the preview renderer) read.

Everything written here is in Unity's space: X mirrored back, UV origin bottom-left, clockwise triangles.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import assemble
from .fit import FittedOutfit
from .profile import FLIP


def _trs(matrix: np.ndarray):
    """Position, rotation (x, y, z, w) and scale of a 4x4 matrix."""
    scale = np.linalg.norm(matrix[:3, :3], axis=0)
    r = matrix[:3, :3] / np.maximum(scale, 1e-12)
    if np.linalg.det(r) < 0:
        r[:, 0] *= -1
        scale[0] *= -1
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    return matrix[:3, 3].tolist(), [float(x) for x in q], scale.tolist()


def _layers(mesh, bundle) -> dict[int, dict]:
    """How to draw sub-meshes that are the same triangles drawn twice with different materials.

    The game does this for a lining: the second copy is pushed inwards by its shader. Drawing the
    outer copy's front faces and the inner copy's back faces gives the same picture without the
    two fighting for the same pixels. Copies that are not pushed are simply drawn in order."""
    out: dict[int, dict] = {}
    seen: dict[bytes, int] = {}
    for s, primitive in enumerate(mesh.primitives):
        key = np.sort(np.sort(primitive.indices, axis=1), axis=0).tobytes()
        if key not in seen:
            seen[key] = s
            continue
        first = seen[key]

        def pushed(index):
            return float(bundle.materials.get(mesh.primitives[index].material, {}).get("floats", {}).get("_DisplaceFull", 0.0))

        difference = pushed(s) - pushed(first)
        if difference < 0:
            out[first], out[s] = {"cull": "back"}, {"cull": "front"}
        elif difference > 0:
            out[first], out[s] = {"cull": "front"}, {"cull": "back"}
        else:
            out[s] = {"queue_offset": out.get(first, {}).get("queue_offset", 0) + 1}
    return out


def write(fitted: FittedOutfit, folder: str | Path, overrides: dict | None = None, groups: list[dict] | None = None,
          checked: dict | None = None, foot: dict | None = None) -> Path:
    """groups: the menu groups if the caller already made them (see pipeline). checked: the pose check's summary.
    foot: the foot state and floor of this outfit (see heel.py)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fitter, outfit = fitted.fitter, fitted.outfit
    profile, bundle = fitter.profile, fitter.bundle
    nodes = profile.nodes
    armature = profile.node_by_path[profile.config["armature"]]

    # Avatar bones the outfit needs: the ones it is skinned to or hangs bones on, and their parents.
    needed: set[int] = set()

    def need(node: int):
        while node >= 0 and node not in needed:
            needed.add(node)
            if node == armature:
                break
            node = nodes[node]["parent"]

    for mesh in fitted.meshes:
        for name in mesh.bone_names:
            if name.startswith("avatar:"):
                need(int(name[7:]))
    for bone in fitted.bones:
        if bone.parent is None:
            need(bone.avatar_parent)
    need(armature)
    overrides = overrides or {}
    sway_notes: list[str] = []  # colliders and chains of the game that were left out, and why
    all_colliders = assemble.colliders(fitted, sway_notes)
    sway = assemble.physbones(fitted, all_colliders, overrides.get("sway"), sway_notes)
    # Outfits that were not taken from the game bring their own sway (see sheet.py).
    all_colliders.update(getattr(fitted, "more_colliders", {}))
    sway += getattr(fitted, "more_sway", [])
    used_colliders = {name for setting in sway for name in setting["colliders"]}
    collider_list = [all_colliders[name] for name in all_colliders if name in used_colliders]
    by_path = {node["path"]: i for i, node in enumerate(nodes)}
    for collider in collider_list:
        need(by_path[collider["avatar_parent"]])
    hips = profile.humanoid["hips"]
    anchor = profile.humanoid.get("chest", profile.humanoid.get("spine", hips))
    need(hips)

    def relative(node: int) -> str:
        """Path from the avatar root, e.g. Armature/Hips/Spine."""
        return nodes[node]["path"]

    avatar_bones = [{
        "path": relative(i), "name": nodes[i]["name"],
        "parent": relative(nodes[i]["parent"]) if i != armature else None,
        "position": nodes[i]["local_position"], "rotation": nodes[i]["local_rotation"], "scale": nodes[i]["local_scale"],
    } for i in sorted(needed)]

    world = {bone.name: FLIP @ bone.matrix @ FLIP for bone in fitted.bones}
    bones = []
    for bone in fitted.bones:
        if bone.parent is not None:
            parent_world = world[bone.parent]
        else:
            parent_world = np.array(nodes[bone.avatar_parent]["matrix"], dtype=np.float64).reshape(4, 4)
        position, rotation, _ = _trs(np.linalg.inv(parent_world) @ world[bone.name])
        scale = np.linalg.norm(parent_world[:3, :3], axis=0)
        bones.append({
            "name": bone.name, "source": bone.source, "parent": bone.parent,
            "avatar_parent": None if bone.parent is not None else relative(bone.avatar_parent),
            "position": position, "rotation": rotation, "scale": (1.0 / scale).tolist(),
        })

    used_materials: dict[str, dict] = {}
    meshes = []
    for number, mesh in enumerate(fitted.meshes):
        stem = f"mesh_{number:03d}"
        (mesh.positions * [-1, 1, 1]).astype(np.float32).tofile(folder / f"{stem}.positions.f32")
        (mesh.normals * [-1, 1, 1]).astype(np.float32).tofile(folder / f"{stem}.normals.f32")
        if mesh.uvs:
            uv = mesh.uvs[0].copy()
            uv[:, 1] = 1 - uv[:, 1]
        else:
            uv = np.zeros((len(mesh.positions), 2))
        uv.astype(np.float32).tofile(folder / f"{stem}.uv0.f32")
        order = np.argsort(-mesh.weights, axis=1)[:, :4]
        if order.shape[1] < 4:
            order = np.pad(order, ((0, 0), (0, 4 - order.shape[1])))
        picked = np.take_along_axis(mesh.weights, order[:, :mesh.weights.shape[1]], axis=1)
        if picked.shape[1] < 4:
            picked = np.pad(picked, ((0, 0), (0, 4 - picked.shape[1])))
        order.astype(np.int32).tofile(folder / f"{stem}.bone_index.i32")
        picked.astype(np.float32).tofile(folder / f"{stem}.bone_weight.f32")
        submeshes = []
        layers = _layers(mesh, bundle)
        for s, primitive in enumerate(mesh.primitives):
            primitive.indices[:, [0, 2, 1]].astype(np.int32).tofile(folder / f"{stem}.triangles_{s}.i32")
            submeshes.append({"material": primitive.material, "triangles": int(len(primitive.indices))})
            if primitive.material and primitive.material not in used_materials:
                info = bundle.materials.get(primitive.material, {})
                light = bundle.texture(primitive.material, "light") or bundle.texture(primitive.material, None)
                dark = bundle.texture(primitive.material, "dark")
                used_materials[primitive.material] = {
                    "shader": info.get("shader"), "blend": info.get("blend_mode", "opaque"), "role": info.get("role"),
                    "light": str((bundle.folder / light).resolve()) if light else None,
                    "dark": str((bundle.folder / dark).resolve()) if dark else None,
                    "colors": info.get("colors", {}), "floats": info.get("floats", {}),
                    "cull": layers.get(s, {}).get("cull", "off"), "queue_offset": layers.get(s, {}).get("queue_offset", 0),
                }
        meshes.append({
            "name": mesh.name, "file": stem, "kind": mesh.kind, "slot": mesh.slot, "attach": mesh.attach, "rigid": mesh.rigid,
            "vertices": int(len(mesh.positions)), "submeshes": submeshes,
            "bones": [relative(int(n[7:])) if n.startswith("avatar:") else n for n in mesh.bone_names],
            "bone_is_avatar": [n.startswith("avatar:") for n in mesh.bone_names],
            "stats": mesh.stats,
        })

    groups = groups if groups is not None else assemble.groups(fitted)
    recipe = {
        "format": 1,
        "character": bundle.name, "outfit": outfit.index,
        "profile": profile.config["name"], "avatar_root": profile.config["avatar_root"], "armature": profile.config["armature"],
        "avatar_bones": avatar_bones, "bones": bones, "meshes": meshes, "materials": used_materials,
        "physbones": sway, "colliders": collider_list, "sway_notes": sway_notes,
        "groups": groups, "pose_check": checked, "foot": foot,
        "root_bone": relative(hips), "probe_anchor": relative(anchor),
    }
    path = folder / "recipe.json"
    path.write_text(json.dumps(recipe, ensure_ascii=False, indent=1), encoding="utf-8")
    return path
