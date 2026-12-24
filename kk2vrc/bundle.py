"""An exported bundle (the game exporter's output folder) as Python data. Space: glTF (metres, Y up, +Z front)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .glb import Glb, Mesh

# Body meshes that are never wanted: effects the game shows only in certain states.
BODY_EFFECT_MESHES = ("cf_O_namida", "cf_O_gag_eye", "o_tang_2")


@dataclass
class Bone:
    id: str
    parent: str | None
    group: str
    role: str | None
    matrix: np.ndarray  # world rest, 4x4
    in_body: bool       # part of the game's own body skeleton


class Bundle:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.manifest = self._json("manifest.json")
        self.materials = {m["id"]: m for m in self._json("materials.json")["materials"]}
        self.physics = self._json("physics.json")
        self.skeleton = {b["id"]: b for b in self._json("skeleton.json")["bones"]}
        self.outfits = sorted(p["outfit"] for p in self.manifest["passes"] if p["kind"] == "outfit")
        self._body = Glb(self.folder / "body.glb")
        self.body_meshes = {m.name: m for m in self._body.meshes()}
        self.body_bones = {n.name for n in self._body.nodes}
        self.roles = {b["role"]: b["id"] for b in self.skeleton.values() if b.get("role")}

    def _json(self, name: str):
        return json.loads((self.folder / name).read_text(encoding="utf-8"))

    @property
    def name(self) -> str:
        return (self.manifest.get("character_name") or "character").strip()

    def body_position(self, bone: str) -> np.ndarray:
        return self._body.nodes[self._body.node_index[bone]].matrix[:3, 3].copy()

    def outfit(self, index: int) -> "OutfitPass":
        return OutfitPass(self, index)

    def texture(self, material: str, variant: str | None = "light", role: str = "main") -> str | None:
        """Path (relative to the bundle) of a material's texture, plain patterns only."""
        info = self.materials.get(material)
        if not info:
            return None
        for t in info["textures"]:
            if t.get("role") == role and t.get("variant") == variant and not t.get("pattern"):
                return t["file"]
        return None


class OutfitPass:
    def __init__(self, bundle: Bundle, index: int):
        self.bundle = bundle
        self.index = index
        folder = bundle.folder / "outfits" / f"{index:02d}"
        glb = Glb(folder / "outfit.glb")
        self.info = {m["id"]: m for m in json.loads((folder / "outfit.json").read_text(encoding="utf-8"))["meshes"]}
        self.meshes: list[Mesh] = [m for m in glb.meshes() if not self.info.get(m.name, {}).get("alternate")]
        self.bones: dict[str, Bone] = {}
        for number, node in enumerate(glb.nodes):
            if "mesh" in glb.json["nodes"][number]:
                continue  # a mesh node, not a bone (a rigid mesh's bone has the same name)
            data = bundle.skeleton.get(node.name, {})
            parent = glb.nodes[node.parent].name if node.parent >= 0 else None
            self.bones[node.name] = Bone(node.name, parent, data.get("group", "helper"), data.get("role"),
                                         node.matrix, node.name in bundle.body_bones)
        self.chains = [c for c in bundle.physics["chains"] if c["outfit"] == index]
        self.colliders = {c["name"]: c for c in bundle.physics["colliders"] if c["outfit"] in (None, index)}

    def ancestors(self, bone: str):
        current = self.bones[bone].parent
        while current is not None and current in self.bones:
            yield current
            current = self.bones[current].parent
