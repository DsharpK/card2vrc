"""Minimal reader for binary glTF (.glb) files: nodes, skins and mesh primitives as numpy arrays."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass
class Primitive:
    material: str | None
    indices: np.ndarray  # (T, 3) into the mesh's vertices


@dataclass
class Mesh:
    name: str
    node: int
    positions: np.ndarray            # (N, 3)
    normals: np.ndarray | None
    uvs: list[np.ndarray]            # each (N, 2)
    colors: np.ndarray | None
    joints: np.ndarray | None        # (N, 4) indices into skin_joints
    weights: np.ndarray | None       # (N, 4)
    skin_joints: list[str]           # bone names
    inverse_bind: np.ndarray | None  # (J, 4, 4)
    primitives: list[Primitive]
    morphs: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (N, 3) position offsets
    morph_normals: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class Node:
    name: str
    parent: int
    translation: np.ndarray
    rotation: np.ndarray  # x, y, z, w
    scale: np.ndarray
    matrix: np.ndarray    # world, (4, 4)


class Glb:
    def __init__(self, path: str | Path):
        data = Path(path).read_bytes()
        magic, _version, _length = struct.unpack_from("<4sII", data, 0)
        if magic != b"glTF":
            raise ValueError(f"{path} is not a .glb file")
        offset = 12
        self.json = None
        self.bin = b""
        while offset < len(data):
            size, kind = struct.unpack_from("<I4s", data, offset)
            chunk = data[offset + 8:offset + 8 + size]
            if kind == b"JSON":
                self.json = json.loads(chunk.decode("utf-8"))
            elif kind == b"BIN\x00":
                self.bin = chunk
            offset += 8 + size
        self.nodes = self._nodes()
        self.node_index = {n.name: i for i, n in enumerate(self.nodes)}

    def accessor(self, index: int) -> np.ndarray:
        a = self.json["accessors"][index]
        view = self.json["bufferViews"][a["bufferView"]]
        dtype = np.dtype(_COMPONENT[a["componentType"]])
        width = _WIDTH[a["type"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = view.get("byteStride", 0)
        count = a["count"]
        if stride and stride != dtype.itemsize * width:
            raw = np.frombuffer(self.bin, dtype=np.uint8, count=stride * (count - 1) + dtype.itemsize * width, offset=start)
            rows = np.lib.stride_tricks.as_strided(raw, shape=(count, dtype.itemsize * width), strides=(stride, 1))
            out = np.ascontiguousarray(rows).view(dtype).reshape(count, width)
        else:
            out = np.frombuffer(self.bin, dtype=dtype, count=count * width, offset=start).reshape(count, width)
        if a.get("normalized") and dtype != np.float32:
            out = out.astype(np.float32) / np.iinfo(dtype).max
        return out[:, 0] if width == 1 else out

    def _nodes(self) -> list[Node]:
        raw = self.json.get("nodes", [])
        parent = [-1] * len(raw)
        for i, n in enumerate(raw):
            for c in n.get("children", []):
                parent[c] = i
        nodes: list[Node] = []
        local = []
        for i, n in enumerate(raw):
            t = np.array(n.get("translation", [0, 0, 0]), dtype=np.float64)
            r = np.array(n.get("rotation", [0, 0, 0, 1]), dtype=np.float64)
            s = np.array(n.get("scale", [1, 1, 1]), dtype=np.float64)
            if "matrix" in n:
                m = np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
            else:
                m = trs(t, r, s)
            local.append(m)
            nodes.append(Node(n.get("name", f"node{i}"), parent[i], t, r, s, m))
        done = [False] * len(raw)

        def world(i):
            if not done[i]:
                if parent[i] >= 0:
                    nodes[i].matrix = world(parent[i]) @ local[i]
                done[i] = True
            return nodes[i].matrix

        for i in range(len(raw)):
            world(i)
        return nodes

    def meshes(self) -> list[Mesh]:
        out = []
        materials = [m.get("name") for m in self.json.get("materials", [])]
        for node_index, n in enumerate(self.json.get("nodes", [])):
            if "mesh" not in n:
                continue
            m = self.json["meshes"][n["mesh"]]
            skin = self.json["skins"][n["skin"]] if "skin" in n else None
            skin_joints = [self.nodes[j].name for j in skin["joints"]] if skin else []
            inverse_bind = None
            if skin and "inverseBindMatrices" in skin:
                inverse_bind = self.accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
            positions, normals, colors, joints, weights = [], [], [], [], []
            uvs: list[list[np.ndarray]] = []
            primitives = []
            target_names = (m.get("extras") or {}).get("targetNames") or []
            morph_parts: dict[int, list[np.ndarray]] = {}
            morph_normal_parts: dict[int, list[np.ndarray]] = {}
            base = 0
            for p in m["primitives"]:
                a = p["attributes"]
                pos = self.accessor(a["POSITION"]).astype(np.float64)
                count = len(pos)
                positions.append(pos)
                normals.append(self.accessor(a["NORMAL"]).astype(np.float64) if "NORMAL" in a else np.zeros((count, 3)))
                colors.append(self.accessor(a["COLOR_0"]).astype(np.float64) if "COLOR_0" in a else None)
                k = 0
                while f"TEXCOORD_{k}" in a:
                    while len(uvs) <= k:
                        uvs.append([])
                    uvs[k].append(self.accessor(a[f"TEXCOORD_{k}"]).astype(np.float64))
                    k += 1
                if "JOINTS_0" in a:
                    joints.append(self.accessor(a["JOINTS_0"]).astype(np.int32))
                    weights.append(self.accessor(a["WEIGHTS_0"]).astype(np.float64))
                index = self.accessor(p["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in p else np.arange(count).reshape(-1, 3)
                primitives.append(Primitive(materials[p["material"]] if "material" in p else None, index + base))
                for t, target in enumerate(p.get("targets", [])):
                    morph_parts.setdefault(t, []).append(self.accessor(target["POSITION"]).astype(np.float64) if "POSITION" in target else np.zeros((count, 3)))
                    morph_normal_parts.setdefault(t, []).append(self.accessor(target["NORMAL"]).astype(np.float64) if "NORMAL" in target else np.zeros((count, 3)))
                base += count
            total = base
            morphs, morph_normals = {}, {}
            for t, parts in morph_parts.items():
                name = target_names[t] if t < len(target_names) else f"target{t}"
                merged = np.concatenate(parts)
                if len(merged) == total:
                    morphs[name] = merged
                    morph_normals[name] = np.concatenate(morph_normal_parts[t])
            color = None
            if colors and all(c is not None for c in colors):
                color = np.concatenate([c if c.shape[1] == 4 else np.hstack([c, np.ones((len(c), 1))]) for c in colors])
            out.append(Mesh(
                name=n.get("name", m.get("name", "mesh")), node=node_index,
                positions=np.concatenate(positions), normals=np.concatenate(normals),
                uvs=[np.concatenate(u) for u in uvs if sum(len(x) for x in u) == total], colors=color,
                joints=np.concatenate(joints) if joints else None, weights=np.concatenate(weights) if weights else None,
                skin_joints=skin_joints, inverse_bind=inverse_bind, primitives=primitives, morphs=morphs, morph_normals=morph_normals))
        return out


def quaternion_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def trs(t: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quaternion_matrix(r) * s
    m[:3, 3] = t
    return m
