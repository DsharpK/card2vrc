"""An avatar profile: the target avatar's skeleton and body, as written by the Unity profile exporter.

Unity data is left-handed; everything here is converted to glTF space (X mirrored), the space the
exported bundles use. `unity_*` fields keep the original values for writing results back.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FLIP = np.diag([-1.0, 1.0, 1.0, 1.0])


def human_key(name: str) -> str:
    """'Left Thumb Proximal' / 'LeftUpperArm' -> 'left_thumb_proximal' / 'left_upper_arm'."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name.replace(" ", "")).lower()


@dataclass
class AvatarMesh:
    name: str
    positions: np.ndarray   # as shaped and posed now, avatar-root space
    normals: np.ndarray
    triangles: np.ndarray   # (T, 3)
    submeshes: list[tuple[int, int]]  # triangle ranges
    bone_nodes: np.ndarray  # (N, 4) node indices
    bone_weights: np.ndarray
    materials: list[str | None]
    shapes: list[dict]
    folder: Path
    shift: np.ndarray | None = None  # how far extra blend shapes (Profile(shapes=...)) moved each vertex

    def shape_delta(self, index: int) -> np.ndarray:
        """Blend shape offsets as Unity stores them: in the mesh's own axes."""
        return np.fromfile(self.folder / f"shape_{index:03d}.f32", dtype=np.float32).reshape(-1, 3).astype(np.float64)

    def shape_delta_root(self, index: int, rotation: np.ndarray) -> np.ndarray:
        """The same offsets in avatar-root space (glTF axes), for an avatar standing in its rest pose.
        rotation: the 3x3 part of the mesh object's world matrix."""
        return (self.shape_delta(index) * [-1, 1, 1]) @ rotation.T


class Profile:
    def __init__(self, folder: str | Path, shapes: dict[str, dict[str, float]] | None = None):
        """shapes: {mesh name: {blend shape name: weight 0-100}} to add to how the avatar is shaped now,
        for fitting to a body state the outfit will switch on (a heel height, for example)."""
        self.folder = Path(folder)
        self.shapes = shapes or {}
        self.config = json.loads((self.folder / "config.json").read_text(encoding="utf-8"))
        unity = self.folder / "unity"
        data = json.loads((unity / "profile.json").read_text(encoding="utf-8"))
        self.data = data
        self.nodes = data["nodes"]
        for n in self.nodes:
            n["world"] = FLIP @ np.array(n["matrix"], dtype=np.float64).reshape(4, 4) @ FLIP
        self.node_by_name: dict[str, int] = {}
        for i, n in enumerate(self.nodes):
            self.node_by_name.setdefault(n["name"], i)
        self.node_by_path = {n["path"]: i for i, n in enumerate(self.nodes)}
        self.humanoid = {human_key(h): self.node_by_name[b] for h, b in data.get("humanoid", {}).items() if b in self.node_by_name}
        self.materials = data["materials"]
        self.components = data["components"]
        self._meshes: dict[str, AvatarMesh] = {}
        self._entries = {}
        for entry in data["meshes"]:
            self._entries.setdefault(entry["name"], entry)
        self._unity = unity

    def position(self, node: int) -> np.ndarray:
        return self.nodes[node]["world"][:3, 3].copy()

    def shaped_position(self, node: int) -> np.ndarray:
        """Where the body around a bone is, once the extra blend shapes are on. A blend shape moves the
        mesh but not the bones; for fitting, a foot that was turned by one points where its mesh points."""
        point = self.position(node)
        for name in self.shapes:
            mesh = self.mesh(name)
            if mesh.shift is None:
                continue
            base = mesh.positions - mesh.shift
            distance = np.linalg.norm(base - point, axis=1)
            near = distance < 0.03
            if near.sum() >= 10:
                weight = (1.0 - distance[near] / 0.03) ** 2
                return point + (mesh.shift[near] * weight[:, None]).sum(axis=0) / weight.sum()
        return point

    def joint(self, human: str) -> np.ndarray | None:
        node = self.humanoid.get(human)
        return None if node is None else self.position(node)

    def ancestors(self, node: int):
        node = self.nodes[node]["parent"]
        while node >= 0:
            yield node
            node = self.nodes[node]["parent"]

    def mesh_node(self, name: str) -> int:
        """The node that carries the mesh's renderer."""
        return self._entries[name]["node"]

    def mesh(self, name: str) -> AvatarMesh:
        if name in self._meshes:
            return self._meshes[name]
        entry = self._entries[name]
        folder = self._unity / entry["folder"]

        def floats(file, width):
            return np.fromfile(folder / file, dtype=np.float32).reshape(-1, width).astype(np.float64)

        positions = floats("baked_positions.f32", 3) * [-1, 1, 1]
        normals = floats("baked_normals.f32", 3) * [-1, 1, 1]
        triangles, ranges, start = [], [], 0
        for s, count in enumerate(entry["submesh_triangles"]):
            t = np.fromfile(folder / f"submesh_{s}.i32", dtype=np.int32).reshape(-1, 3).astype(np.int64)
            t = t[:, [0, 2, 1]]  # mirroring X reverses the winding
            triangles.append(t)
            ranges.append((start, start + len(t)))
            start += len(t)
        extra = self.shapes.get(name) or {}
        shift = None
        if extra:
            before = positions
            rotation = self.nodes[entry["node"]]["world"][:3, :3]
            index_of = {shape["name"]: i for i, shape in enumerate(entry["shapes"])}
            unshaped = AvatarMesh(name, positions, normals, np.zeros((0, 3), dtype=np.int64), [], np.zeros((0, 4)), np.zeros((0, 4)),
                                  [], entry["shapes"], folder)
            for shape, weight in extra.items():
                positions = positions + unshaped.shape_delta_root(index_of[shape], rotation) * (weight / 100.0)
            from . import geometry
            normals = geometry.vertex_normals(positions, np.concatenate(triangles))
            shift = positions - before
        bones = np.array(entry["bones"], dtype=np.int64)
        index = np.fromfile(folder / "bone_indices.i32", dtype=np.int32).reshape(-1, 4)
        mesh = AvatarMesh(
            name=name, positions=positions, normals=normals, triangles=np.concatenate(triangles), submeshes=ranges,
            bone_nodes=bones[index], bone_weights=floats("bone_weights.f32", 4), materials=entry["materials"],
            shapes=entry["shapes"], folder=folder, shift=shift)
        self._meshes[name] = mesh
        return mesh
