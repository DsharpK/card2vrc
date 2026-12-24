"""Fit a game character's clothes, hair and accessories to an avatar.

The idea, in the order the code runs:
1. Joints: match the game skeleton's joints to the avatar's humanoid joints.
2. Segment transforms: one affine transform per body segment (torso, upper arm, a finger bone...)
   that takes the game body's segment onto the avatar's.
3. Body registration: the game body, moved by those transforms, is pulled onto the avatar's body
   surface with a smooth iterative closest-point pass. Every game body vertex then knows where it
   belongs on the avatar.
4. Space warp: any point near the game body moves the way the body near it moved. Clothes, hair and
   accessories are carried by this warp, so nothing depends on how they were skinned.
5. Clean-up: clothes are kept just outside the avatar's skin.
6. Skinning: weights on game body bones are replaced by the avatar body's own weights (close to the
   skin) or by the matching avatar bone (further away); bones the avatar doesn't have (skirt, hair,
   accessory chains) are kept and hung on the right avatar bone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.spatial import cKDTree

from . import geometry as geo
from .bundle import Bundle, OutfitPass
from .glb import Mesh
from .profile import Profile

FINGERS = ("thumb", "index", "middle", "ring", "little")
PHALANGES = ("proximal", "intermediate", "distal")
KEPT_GROUPS = ("skirt", "hair", "accessory")
# Game bones that mark a joint better than the bone carrying the humanoid role.
KK_ANKLE = {"left": "cf_j_leg03_L", "right": "cf_j_leg03_R"}
KK_FINGER_TIP = "cf_j_{finger}04_{side}"


def _segments() -> dict[str, str | None]:
    """Segment name -> parent segment."""
    parents: dict[str, str | None] = {"torso": None, "neck": "torso", "head": "neck"}
    for side in ("left", "right"):
        parents[f"{side}_upper_arm"] = "torso"
        parents[f"{side}_lower_arm"] = f"{side}_upper_arm"
        parents[f"{side}_hand"] = f"{side}_lower_arm"
        for finger in FINGERS:
            previous = f"{side}_hand"
            for phalanx in PHALANGES:
                name = f"{side}_{finger}_{phalanx}"
                parents[name] = previous
                previous = name
        parents[f"{side}_upper_leg"] = "torso"
        parents[f"{side}_lower_leg"] = f"{side}_upper_leg"
        parents[f"{side}_foot"] = f"{side}_lower_leg"
        parents[f"{side}_toes"] = f"{side}_foot"
    return parents


SEGMENT_PARENT = _segments()
SEGMENTS = list(SEGMENT_PARENT)
SEGMENT_INDEX = {s: i for i, s in enumerate(SEGMENTS)}


def _allowed() -> np.ndarray:
    """allowed[a, b]: a point of segment a may be matched to surface of segment b."""
    n = len(SEGMENTS)
    allowed = np.eye(n, dtype=bool)
    for s, p in SEGMENT_PARENT.items():
        if p is not None:
            allowed[SEGMENT_INDEX[s], SEGMENT_INDEX[p]] = allowed[SEGMENT_INDEX[p], SEGMENT_INDEX[s]] = True
    for side in ("left", "right"):  # the palm meets every finger root
        for finger in FINGERS:
            for phalanx in PHALANGES:
                allowed[SEGMENT_INDEX[f"{side}_{finger}_{phalanx}"], SEGMENT_INDEX[f"{side}_hand"]] = True
    return allowed


ALLOWED = _allowed()


@dataclass
class FittedBone:
    name: str
    parent: str | None       # another fitted bone, or None when it hangs on an avatar bone
    avatar_parent: int       # avatar node index it hangs on (used when parent is None)
    matrix: np.ndarray       # world rest, glTF space, no scale
    source: str              # game bone id


@dataclass
class FittedMesh:
    name: str
    kind: str                # "clothes" | "hair" | "accessory"
    slot: str                # where the game had it: "top", "accessory 14", ...
    attach: str              # game attachment point for accessories, "" otherwise
    positions: np.ndarray
    normals: np.ndarray
    uvs: list[np.ndarray]
    primitives: list         # glb.Primitive
    bone_names: list[str]    # avatar bone names are prefixed "avatar:<node index>"
    weights: np.ndarray      # (N, len(bone_names))
    rigid: bool
    stats: dict = field(default_factory=dict)
    game_offset: np.ndarray | None = None  # how far each vertex was from the skin in the game (negative: under it)
    unpushed: np.ndarray | None = None     # positions before vertices were moved out of the avatar's skin


class Fitter:
    def __init__(self, bundle: Bundle, profile: Profile, log: Callable[[str], None] = print):
        self.bundle, self.profile, self.log = bundle, profile, log
        self._joints()
        self._avatar_surfaces()
        self._game_body()
        self._head_fit()
        self._segment_transforms()
        self._register_body()
        self._build_warp()

    # ---- 1. joints ----------------------------------------------------------------------------

    def _joints(self):
        b, p = self.bundle, self.profile
        kk: dict[str, np.ndarray] = {}
        av: dict[str, np.ndarray] = {}
        self.kk_joint_bone: dict[str, str] = {}

        def kk_set(joint, bone):
            if bone in b._body.node_index:
                kk[joint] = b.body_position(bone)
                self.kk_joint_bone[joint] = bone

        for role, bone in b.roles.items():
            kk_set(role, bone)
        for side in ("left", "right"):
            kk_set(f"{side}_ankle", KK_ANKLE[side] if KK_ANKLE[side] in b._body.node_index else b.roles.get(f"{side}_foot"))
            for finger in FINGERS:
                kk_set(f"{side}_{finger}_tip", KK_FINGER_TIP.format(finger=finger, side="L" if side == "left" else "R"))
        av = self._avatar_joints()
        self.kk, self.av = kk, av
        for joint in ("neck", "head", "left_upper_arm", "left_lower_arm", "left_hand", "left_upper_leg", "left_lower_leg", "left_ankle"):
            if joint not in kk or joint not in av:
                raise ValueError(f"Joint '{joint}' is missing on the {'game character' if joint not in kk else 'avatar'}")

    def _avatar_joints(self) -> dict[str, np.ndarray]:
        p = self.profile
        av: dict[str, np.ndarray] = {}
        for human, node in p.humanoid.items():
            av[human] = p.shaped_position(node)
        self.avatar_joint_node = dict(p.humanoid)
        for joint, name in p.config.get("extra_joints", {}).items():
            if name in p.node_by_name:
                av[joint] = p.shaped_position(p.node_by_name[name])
                self.avatar_joint_node[joint] = p.node_by_name[name]
        for side in ("left", "right"):
            if f"{side}_foot" in av:
                av[f"{side}_ankle"] = av[f"{side}_foot"]
            for finger in FINGERS:
                distal = p.humanoid.get(f"{side}_{finger}_distal")
                if distal is None:
                    continue
                children = [i for i, n in enumerate(p.nodes) if n["parent"] == distal]
                if children:
                    av[f"{side}_{finger}_tip"] = p.position(children[0])
        return av

    @classmethod
    def avatar_only(cls, profile: Profile, bundle=None, log: Callable[[str], None] = print) -> "Fitter":
        """The avatar's side of a fitter, without a game character: for outfits that are made on the avatar
        itself (see sheet.py). `bundle` only has to say what its materials look like."""
        self = cls.__new__(cls)
        self.bundle, self.profile, self.log = bundle, profile, log
        self.kk, self.kk_joint_bone = {}, {}
        self.av = self._avatar_joints()
        self._avatar_surfaces()
        return self

    # ---- avatar surfaces -----------------------------------------------------------------------

    def _avatar_segment_of_nodes(self) -> np.ndarray:
        p = self.profile
        anchor: dict[int, str] = {}
        for segment in SEGMENTS:
            joint = {"torso": "hips"}.get(segment, segment)
            joint = joint.replace("_foot", "_ankle") if joint.endswith("_foot") else joint
            node = self.avatar_joint_node.get(joint) or self.avatar_joint_node.get(joint.replace("_ankle", "_foot"))
            if node is not None:
                anchor[node] = segment
        out = np.zeros(len(p.nodes), dtype=np.int64)
        for i in range(len(p.nodes)):
            current = i
            while current >= 0 and current not in anchor:
                current = p.nodes[current]["parent"]
            out[i] = SEGMENT_INDEX[anchor[current]] if current >= 0 else 0
        return out

    def _avatar_surfaces(self):
        p = self.profile
        node_segment = self._avatar_segment_of_nodes()
        self.avatar_node_segment = node_segment
        vertices, normals, triangles, bone_nodes, bone_weights, is_head = [], [], [], [], [], []
        base = 0
        for kind in ("body_meshes", "head_meshes"):
            for name in p.config[kind]:
                m = p.mesh(name)
                vertices.append(m.positions)
                normals.append(m.normals)
                triangles.append(m.triangles + base)
                bone_nodes.append(m.bone_nodes)
                bone_weights.append(m.bone_weights)
                is_head.append(np.full(len(m.positions), kind == "head_meshes"))
                base += len(m.positions)
        self.av_vertices = np.concatenate(vertices)
        self.av_normals = np.concatenate(normals)
        self.av_triangles = np.concatenate(triangles)
        self.av_bone_nodes = np.concatenate(bone_nodes)
        self.av_bone_weights = np.concatenate(bone_weights)
        self.av_is_head = np.concatenate(is_head)
        dominant = self.av_bone_nodes[np.arange(len(self.av_vertices)), np.argmax(self.av_bone_weights, axis=1)]
        self.av_vertex_segment = node_segment[dominant]
        # The head mesh may be skinned to copies of the bones; call all of it "head" below the skull.
        head_segment = SEGMENT_INDEX["head"]
        self.av_vertex_segment[self.av_is_head] = head_segment
        self.av_surface = geo.Surface(self.av_vertices, self.av_triangles, self.av_normals)
        self.av_triangle_segment = self.av_vertex_segment[self.av_triangles[:, 0]]
        head_triangles = self.av_triangles[self.av_is_head[self.av_triangles[:, 0]]]
        self.av_head_surface = geo.Surface(self.av_vertices, head_triangles, self.av_normals) if len(head_triangles) else None
        self._segment_surfaces: dict[int, geo.Surface | None] = {}

    def _surface_for(self, segment: int) -> geo.Surface | None:
        """Avatar surface a point of this segment may be matched to."""
        if segment not in self._segment_surfaces:
            keep = ALLOWED[segment][self.av_triangle_segment]
            self._segment_surfaces[segment] = geo.Surface(self.av_vertices, self.av_triangles[keep], self.av_normals) if keep.sum() >= 8 else None
        return self._segment_surfaces[segment]

    # ---- game body -----------------------------------------------------------------------------

    def _kk_segment_of_bone(self, bones: dict) -> dict[str, int]:
        """Segment of every bone: the nearest ancestor-or-self that starts a segment decides."""
        anchor: dict[str, str] = {}
        for segment in SEGMENTS:
            joint = {"torso": "hips"}.get(segment, segment)
            if segment.endswith("_foot"):
                joint = segment.replace("_foot", "_ankle")
            bone = self.kk_joint_bone.get(joint)
            if bone:
                anchor[bone] = segment
        out: dict[str, int] = {}

        def resolve(name):
            if name in out:
                return out[name]
            if name in anchor:
                out[name] = SEGMENT_INDEX[anchor[name]]
            else:
                parent = bones[name].parent if hasattr(bones[name], "parent") else bones[name]
                out[name] = resolve(parent) if parent is not None and parent in bones else 0
            return out[name]

        for name in bones:
            resolve(name)
        return out

    def _game_body(self):
        b = self.bundle
        body = b.body_meshes.get("o_body_a") or max(b.body_meshes.values(), key=lambda m: len(m.positions))
        self.kk_body = body
        glb = b._body
        parents = {n.name: (glb.nodes[n.parent].name if n.parent >= 0 else None) for i, n in enumerate(glb.nodes) if "mesh" not in glb.json["nodes"][i]}
        self.kk_bone_segment = self._kk_segment_of_bone(parents)
        self.kk_body_parent = parents
        weld = geo.Weld(body.positions)
        self.kk_weld = weld
        self.kk_positions = body.positions[weld.first]
        self.kk_triangles = weld.triangles(np.concatenate([p.indices for p in body.primitives]))
        joint_segment = np.array([self.kk_bone_segment.get(j, 0) for j in body.skin_joints])
        # Per-vertex weight on each segment.
        segment_weight = np.zeros((len(body.positions), len(SEGMENTS)))
        for k in range(body.joints.shape[1]):
            np.add.at(segment_weight, (np.arange(len(body.positions)), joint_segment[body.joints[:, k]]), body.weights[:, k])
        segment_weight /= np.maximum(segment_weight.sum(1, keepdims=True), 1e-12)
        self.kk_segment_weight = weld.down(segment_weight)
        self.kk_vertex_segment = np.argmax(self.kk_segment_weight, axis=1)
        self.kk_surface = geo.Surface(self.kk_positions, self.kk_triangles)
        face = b.body_meshes.get("cf_O_face")
        self.kk_face = face.positions if face is not None else np.zeros((0, 3))
        self.kk_face_triangles = np.concatenate([p.indices for p in face.primitives]) if face is not None else np.zeros((0, 3), dtype=np.int64)

    # ---- head ----------------------------------------------------------------------------------

    def _head_fit(self):
        """Uniform scale and translation taking the game head onto the avatar's head."""
        kk_head, av_head = self.kk["head"], self.av["head"]
        m = np.eye(4)
        m[:3, 3] = av_head - kk_head
        if self.av_head_surface is not None and len(self.kk_face) > 100:
            source = self.kk_face
            target_vertices = self.av_vertices[self.av_is_head]
            scale = (target_vertices[:, 0].max() - target_vertices[:, 0].min()) / max(source[:, 0].max() - source[:, 0].min(), 1e-6)
            shift = np.array([0.0, target_vertices[:, 1].max() - scale * source[:, 1].max(), target_vertices[:, 2].max() - scale * source[:, 2].max()])
            m = np.eye(4)
            m[:3, :3] *= scale
            m[:3, 3] = shift
            for _ in range(30):
                moved = geo.apply(m, source)
                point, _, _, distance = self.av_head_surface.closest(moved, k=6)
                keep = distance <= np.quantile(distance, 0.8)
                m = geo.similarity_fit(source[keep], point[keep], rotation=False)
                m[0, 3] = 0.0  # keep the head centred
            moved = geo.apply(m, source)
            _, _, _, distance = self.av_head_surface.closest(moved, k=6)
            self.log(f"Head fit: scale {m[0, 0]:.3f}, median distance {np.median(distance) * 1000:.1f} mm")
        self.head_matrix = m

    # ---- 2. segment transforms -----------------------------------------------------------------

    def _radius(self, vertices, mask, head, tail):
        axis = tail - head
        length = np.linalg.norm(axis)
        axis = axis / length
        v = vertices[mask] - head
        along = v @ axis
        middle = (along > 0.25 * length) & (along < 0.75 * length)
        if middle.sum() < 12:
            return None
        radial = v[middle] - np.outer(along[middle], axis)
        return float(np.median(np.linalg.norm(radial, axis=1)))

    def _limb(self, hk, tk, ha, ta, radial):
        dk, da = tk - hk, ta - ha
        lk, la = np.linalg.norm(dk), np.linalg.norm(da)
        r = geo.rotation_between(dk, da)
        d = dk / lk
        s = radial * np.eye(3) + (la / lk - radial) * np.outer(d, d)
        m = np.eye(4)
        m[:3, :3] = r @ s
        m[:3, 3] = ha - m[:3, :3] @ hk
        return m

    @staticmethod
    def _foot_marks(vertices: np.ndarray, mask: np.ndarray, joints: dict, side: str):
        """(underside of the heel, tips of the toes) of one foot, or None."""
        ankle, toe = joints.get(f"{side}_ankle"), joints.get(f"{side}_toes")
        if ankle is None or toe is None or mask.sum() < 60:
            return None
        points = vertices[mask]
        behind = points[points[:, 2] < ankle[2] - 0.003]
        if len(behind) < 10:
            return None
        heel = behind[behind[:, 1] <= np.quantile(behind[:, 1], 0.1)].mean(axis=0)
        forward = toe - ankle
        forward /= np.linalg.norm(forward)
        along = (points - ankle) @ forward
        tips = points[along >= np.quantile(along, 0.97)]
        tip = tips.mean(axis=0)
        tip[1] = points[along >= np.quantile(along, 0.85)][:, 1].min()  # the underside there
        return heel, tip

    def _segment_transforms(self):
        kk, av = self.kk, self.av
        transforms = np.tile(np.eye(4), (len(SEGMENTS), 1, 1))
        notes = {}

        # Torso: from the hip joints up to the neck, scaled per axis and sheared front-back.
        k0, k1 = (kk["left_upper_leg"] + kk["right_upper_leg"]) / 2, kk["neck"]
        a0, a1 = (av["left_upper_leg"] + av["right_upper_leg"]) / 2, av["neck"]
        sy = (a1[1] - a0[1]) / (k1[1] - k0[1])
        sx_hips = abs(av["left_upper_leg"][0] - av["right_upper_leg"][0]) / abs(kk["left_upper_leg"][0] - kk["right_upper_leg"][0])
        sx_arms = abs(av["left_upper_arm"][0] - av["right_upper_arm"][0]) / abs(kk["left_upper_arm"][0] - kk["right_upper_arm"][0])
        sx = (sx_hips + sx_arms) / 2
        torso = SEGMENT_INDEX["torso"]

        def depth(vertices, mask, low, high, line0, line1):
            band = mask & (vertices[:, 1] > low[1] + 0.2 * (high[1] - low[1])) & (vertices[:, 1] < low[1] + 0.5 * (high[1] - low[1]))
            if band.sum() < 20:
                return None
            t = (vertices[band, 1] - line0[1]) / (line1[1] - line0[1])
            z = vertices[band, 2] - (line0[2] + t * (line1[2] - line0[2]))
            return np.quantile(z, 0.03), np.quantile(z, 0.97)

        kd = depth(self.kk_positions, self.kk_vertex_segment == torso, k0, k1, k0, k1)
        ad = depth(self.av_vertices, (self.av_vertex_segment == torso) & ~self.av_is_head, a0, a1, a0, a1)
        if kd and ad:
            sz = (ad[1] - ad[0]) / (kd[1] - kd[0])
            z_shift = (ad[0] + ad[1]) / 2 - sz * (kd[0] + kd[1]) / 2
        else:
            sz, z_shift = sx, 0.0
        shear = ((a1[2] - a0[2]) - sz * (k1[2] - k0[2])) / (k1[1] - k0[1])
        m = np.eye(4)
        m[0, 0] = sx
        m[1, 1] = sy
        m[2, 2] = sz
        m[2, 1] = shear
        m[:3, 3] = [0.0, a0[1] - sy * k0[1], a0[2] + z_shift - sz * k0[2] - shear * k0[1]]
        transforms[torso] = m
        notes["torso"] = f"x {sx:.3f} y {sy:.3f} z {sz:.3f}"
        self.torso_scale = (sx, sy, sz)

        head_scale = self.head_matrix[0, 0]
        transforms[SEGMENT_INDEX["head"]] = self.head_matrix

        def limb(segment, head_joint, tail_joint, radial=None, default=None):
            if not all(j in kk and j in av for j in (head_joint, tail_joint)):
                return False
            index = SEGMENT_INDEX[segment]
            if radial is None:
                rk = self._radius(self.kk_positions, self.kk_vertex_segment == index, kk[head_joint], kk[tail_joint])
                ra = self._radius(self.av_vertices, self.av_vertex_segment == index, av[head_joint], av[tail_joint])
                radial = float(np.clip(ra / rk, 0.5, 1.6)) if rk and ra else default
            transforms[index] = self._limb(kk[head_joint], kk[tail_joint], av[head_joint], av[tail_joint], radial)
            axial = np.linalg.norm(av[tail_joint] - av[head_joint]) / np.linalg.norm(kk[tail_joint] - kk[head_joint])
            notes[segment] = f"along {axial:.3f} across {radial:.3f}"
            return True

        limb("neck", "neck", "head", default=(sx + head_scale) / 2)
        for side in ("left", "right"):
            limb(f"{side}_upper_arm", f"{side}_upper_arm", f"{side}_lower_arm", default=sx)
            limb(f"{side}_lower_arm", f"{side}_lower_arm", f"{side}_hand", default=sx)
            limb(f"{side}_upper_leg", f"{side}_upper_leg", f"{side}_lower_leg", default=sx)
            limb(f"{side}_lower_leg", f"{side}_lower_leg", f"{side}_ankle", default=sx)
            # Hand: one scale, turned so that the knuckle line and the middle finger agree.
            hand = SEGMENT_INDEX[f"{side}_hand"]
            needed = [f"{side}_hand", f"{side}_middle_proximal", f"{side}_index_proximal", f"{side}_little_proximal"]
            if all(j in kk and j in av for j in needed):
                def frame(joints):
                    forward = joints[needed[1]] - joints[needed[0]]
                    length = np.linalg.norm(forward)
                    forward = forward / length
                    across = joints[needed[2]] - joints[needed[3]]
                    across = across - forward * (across @ forward)
                    across /= np.linalg.norm(across)
                    return np.stack([forward, across, np.cross(forward, across)], axis=1), length
                fk, lk = frame(kk)
                fa, la = frame(av)
                hand_scale = la / lk
                m = np.eye(4)
                m[:3, :3] = hand_scale * fa @ fk.T
                m[:3, 3] = av[needed[0]] - m[:3, :3] @ kk[needed[0]]
                transforms[hand] = m
                notes[f"{side}_hand"] = f"scale {hand_scale:.3f}"
            else:
                hand_scale = sx
                transforms[hand] = transforms[SEGMENT_INDEX[f"{side}_lower_arm"]]
            for finger in FINGERS:
                chain = [f"{side}_{finger}_{ph}" for ph in PHALANGES] + [f"{side}_{finger}_tip"]
                last = transforms[hand]
                for n, phalanx in enumerate(PHALANGES):
                    segment = f"{side}_{finger}_{phalanx}"
                    if limb(segment, chain[n], chain[n + 1], radial=hand_scale):
                        last = transforms[SEGMENT_INDEX[segment]]
                    elif chain[n] in kk and chain[n] in av:
                        m = last.copy()
                        m[:3, 3] = av[chain[n]] - m[:3, :3] @ kk[chain[n]]
                        transforms[SEGMENT_INDEX[segment]] = last = m
                    else:
                        transforms[SEGMENT_INDEX[segment]] = last
            # Foot: one similarity for foot and toes, from the heel's underside to the tips of the toes.
            # Shoes keep their shape that way and are as long as the avatar's foot, toes included. (The
            # distance ankle -> toe joint says little about that: avatars differ a lot in toe length.)
            foot, toes = SEGMENT_INDEX[f"{side}_foot"], SEGMENT_INDEX[f"{side}_toes"]
            marks_k = self._foot_marks(self.kk_positions, np.isin(self.kk_vertex_segment, [foot, toes]), kk, side)
            marks_a = self._foot_marks(self.av_vertices, np.isin(self.av_vertex_segment, [foot, toes]) & ~self.av_is_head, av, side)
            if marks_k and marks_a:
                (hk, tk), (ha, ta) = marks_k, marks_a
                scale = np.linalg.norm(ta - ha) / np.linalg.norm(tk - hk)
                m = np.eye(4)
                m[:3, :3] = scale * geo.rotation_between(tk - hk, ta - ha)
                m[:3, 3] = (ha + ta) / 2 - m[:3, :3] @ ((hk + tk) / 2)
                transforms[foot] = transforms[toes] = m
                notes[f"{side}_foot"] = f"scale {scale:.3f}"
            elif f"{side}_toes" in kk and f"{side}_toes" in av:
                hk, tk, ha, ta = kk[f"{side}_ankle"], kk[f"{side}_toes"], av[f"{side}_ankle"], av[f"{side}_toes"]
                scale = np.linalg.norm(ta - ha) / np.linalg.norm(tk - hk)
                m = np.eye(4)
                m[:3, :3] = scale * geo.rotation_between(tk - hk, ta - ha)
                m[:3, 3] = ha - m[:3, :3] @ hk
                transforms[foot] = m
                m = m.copy()
                m[:3, 3] = ta - m[:3, :3] @ tk
                transforms[toes] = m
                notes[f"{side}_foot"] = f"scale {scale:.3f}"
            else:
                m = np.eye(4)
                m[:3, :3] = transforms[SEGMENT_INDEX[f"{side}_lower_leg"]][:3, :3]
                m[:3, 3] = av[f"{side}_ankle"] - m[:3, :3] @ kk[f"{side}_ankle"]
                transforms[foot] = transforms[toes] = m
        self.segment_transform = transforms
        self.log("Body proportions (avatar / game): " + "; ".join(f"{k} {v}" for k, v in notes.items() if not k.startswith("right") and "_" not in k.replace("left_", "", 1).replace("_arm", "").replace("_leg", "")))

    # ---- 3. body registration ------------------------------------------------------------------

    def _register_body(self):
        w = self.kk_segment_weight
        affine = np.einsum("ns,sij->nij", w, self.segment_transform)
        self.kk_affine = affine
        start = np.einsum("nij,nj->ni", affine[:, :3, :3], self.kk_positions) + affine[:, :3, 3]
        self.kk_warped = start
        average = geo.adjacency(len(start), self.kk_triangles)
        current = start.copy()
        segments = np.unique(self.kk_vertex_segment)
        schedule = [(80, 0.6)] * 4 + [(30, 0.7)] * 4 + [(10, 0.8)] * 4 + [(3, 1.0)] * 3 + [(1, 1.0)] * 2
        for iterations, step in schedule:
            normals = geo.vertex_normals(current, self.kk_triangles)
            target = current.copy()
            trust = np.zeros(len(current))
            for segment in segments:
                mask = self.kk_vertex_segment == segment
                surface = self._surface_for(int(segment))
                if surface is None:
                    continue
                point, triangle, bary, distance = surface.closest(current[mask], k=8)
                normal = surface.interpolate(surface.normals, triangle, bary)
                agree = np.einsum("ni,ni->n", normal, normals[mask]) > 0.1
                target[mask] = point
                trust[mask] = np.where(agree, 1.0, 0.0)
            move = geo.smooth(target - current, average, iterations, weights=trust + 1e-6)
            current = current + step * move
        self.kk_registered = current
        _, _, _, distance = self.av_surface.closest(current, k=8)
        moved = np.linalg.norm(current - start, axis=1)
        self.log(f"Body match: surface error median {np.median(distance) * 1000:.1f} mm, 95% {np.quantile(distance, 0.95) * 1000:.1f} mm; "
                 f"shape change after scaling median {np.median(moved) * 1000:.1f} mm, max {moved.max() * 1000:.1f} mm")
        self.kk_delta = current - start
        self.kk_delta_coarse = geo.smooth(self.kk_delta, average, 150)

    # ---- 4. space warp -------------------------------------------------------------------------

    def _build_warp(self):
        head = self.segment_transform[SEGMENT_INDEX["head"]]
        # Head nodes: the face mesh, plus a shell around the skull the face mesh doesn't cover.
        face = self.kk_face[::2]
        shell = np.zeros((0, 3))
        if len(self.kk_face):
            centre = np.array([0.0, (self.kk_face[:, 1].max() + self.kk["head"][1]) / 2 + 0.02, self.kk_face[:, 2].mean() - 0.01])
            radius = np.array([np.abs(self.kk_face[:, 0]).max(), (self.kk_face[:, 1].max() - self.kk["head"][1]) / 2 + 0.02, np.abs(self.kk_face[:, 0]).max() * 1.1])
            n = 400
            i = np.arange(n) + 0.5
            phi, theta = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
            sphere = np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], axis=1)
            shell = centre + sphere * radius
            shell = shell[shell[:, 1] > self.kk["head"][1] + 0.01]
        head_nodes = np.concatenate([face, shell])
        self.node_positions = np.concatenate([self.kk_positions, head_nodes])
        head_affine = np.tile(head, (len(head_nodes), 1, 1))
        self.node_affine = np.concatenate([self.kk_affine, head_affine])
        zeros = np.zeros((len(head_nodes), 3))
        self.node_delta = np.concatenate([self.kk_delta, zeros])
        self.node_delta_coarse = np.concatenate([self.kk_delta_coarse, zeros])
        self.node_tree = cKDTree(self.node_positions)

    def warp(self, points: np.ndarray, k: int = 40, chunk: int = 20000, linear: bool = False):
        """Where points given in the game character's space belong on the avatar.

        With linear=True also returns the 3x3 map that says how a small neighbourhood of each point
        turns and stretches."""
        points = np.asarray(points, dtype=np.float64)
        out = np.zeros_like(points)
        maps = np.zeros((len(points), 3, 3)) if linear else None
        for start in range(0, len(points), chunk):
            p = points[start:start + chunk]
            distance, index = self.node_tree.query(p, k=k)
            nearest = distance[:, :1]
            sigma = np.maximum(0.012, 0.6 * nearest)
            weight = np.exp(-0.5 * ((distance - nearest) / sigma) ** 2)
            weight /= weight.sum(axis=1, keepdims=True)
            affine = np.einsum("nk,nkij->nij", weight, self.node_affine[index])
            moved = np.einsum("nij,nj->ni", affine[:, :3, :3], p) + affine[:, :3, 3]
            far = np.clip((nearest - 0.02) / 0.10, 0.0, 1.0)
            far = far * far * (3 - 2 * far)
            fine = np.einsum("nk,nkj->nj", weight, self.node_delta[index])
            coarse = np.einsum("nk,nkj->nj", weight, self.node_delta_coarse[index])
            out[start:start + chunk] = moved + (1 - far) * fine + far * coarse
            if linear:
                maps[start:start + chunk] = affine[:, :3, :3]
        return (out, maps) if linear else out

    # ---- outfits -------------------------------------------------------------------------------

    def _avatar_node_for(self, outfit: OutfitPass, bone: str) -> int:
        """Avatar bone that stands for a game bone: the nearest ancestor with a humanoid role."""
        current = bone
        while current is not None and current in outfit.bones:
            role = outfit.bones[current].role
            if role and role in self.profile.humanoid:
                return self.profile.humanoid[role]
            if current in (KK_ANKLE["left"], KK_ANKLE["right"]):
                side = "left" if current == KK_ANKLE["left"] else "right"
                if f"{side}_foot" in self.profile.humanoid:
                    return self.profile.humanoid[f"{side}_foot"]
            current = outfit.bones[current].parent
        return self.profile.humanoid["hips"]

    @staticmethod
    def _kept(outfit: OutfitPass, bone: str) -> bool:
        b = outfit.bones.get(bone)
        return b is None or not b.in_body or b.group in KEPT_GROUPS

    def _describe(self, outfit: OutfitPass, mesh: Mesh, used: list[str]):
        materials = [self.bundle.materials.get(p.material, {}) for p in mesh.primitives]
        groups = {outfit.bones[u].group for u in used if u in outfit.bones}
        slot, attach = "", ""
        for u in used[:1]:
            for a in [u] + list(outfit.ancestors(u)):
                if a.startswith("ca_slot") and not slot:
                    slot = "accessory " + a[len("ca_slot"):]
                if a.startswith("a_n_") and not attach:
                    attach = a
        total = float(mesh.weights.sum())
        kept_weight = sum(float(mesh.weights[mesh.joints == j].sum()) for j in range(len(mesh.skin_joints))
                          if mesh.skin_joints[j] in used and self._kept(outfit, mesh.skin_joints[j]))
        if any(m.get("role") == "hair" for m in materials) or "hair" in groups or any("hair" in (m.get("shader") or "").lower() for m in materials):
            kind = "hair"
        elif kept_weight < 0.5 * total:
            kind = "clothes"
        else:
            kind = "accessory"
        return kind, slot or mesh.name, attach

    def fit_outfit(self, index: int, margin: float = 0.0015, skip: set[str] | None = None,
                   kinds: dict[str, str] | None = None) -> "FittedOutfit":
        """skip: mesh names to leave out. kinds: mesh name -> "clothes" | "hair" | "accessory", to overrule the guess."""
        outfit = self.bundle.outfit(index)
        skip, kinds = skip or set(), kinds or {}
        meshes: list[FittedMesh] = []
        rigid_transform: dict[str, np.ndarray] = {}
        kept_used: set[str] = set()
        for mesh in outfit.meshes:
            if mesh.joints is None or len(mesh.positions) < 3 or mesh.name in skip:
                continue
            triangles = np.concatenate([p.indices for p in mesh.primitives])
            if len(triangles) < 4 and len(mesh.positions) <= 4:
                continue  # the game's placeholder quads
            active = mesh.weights > 1e-4
            used_index = np.unique(mesh.joints[active])
            used = [mesh.skin_joints[j] for j in used_index]
            kind, slot, attach = self._describe(outfit, mesh, used)
            kind = kinds.get(mesh.name, kind)
            rigid = len(used) == 1 and self._kept(outfit, used[0])
            warped, maps = self.warp(mesh.positions, linear=True)
            stats = {"vertices": int(len(mesh.positions)), "triangles": int(len(triangles))}
            unpushed = None
            if rigid:
                transform = geo.similarity_fit(mesh.positions, warped, rotation=True)
                positions = geo.apply(transform, mesh.positions)
                rotation = transform[:3, :3] / np.cbrt(np.linalg.det(transform[:3, :3]))
                normals = mesh.normals @ rotation.T
                rigid_transform[used[0]] = transform
                stats["scale"] = round(float(np.cbrt(np.linalg.det(transform[:3, :3]))), 3)
            else:
                positions = warped
                inverse = np.linalg.inv(maps)
                normals = np.einsum("nji,nj->ni", inverse, mesh.normals)
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
                unpushed = positions
                if kind != "accessory":
                    positions, pushed = self._push_out(mesh, positions, triangles, margin if kind == "clothes" else margin * 0.5, kind)
                    stats.update(pushed)
            bone_names, weights = self._skin(outfit, mesh, positions, triangles, rigid, kind)
            kept_used.update(n for n in bone_names if not n.startswith("avatar:"))
            offset = self.kk_surface.signed(mesh.positions)[0] if kind == "clothes" and not rigid else None
            meshes.append(FittedMesh(mesh.name, kind, slot, attach, positions, normals, mesh.uvs, mesh.primitives,
                                     bone_names, weights, rigid, stats, offset,
                                     unpushed if kind == "clothes" and not rigid else None))
        bones, chains = self._bones(outfit, kept_used, rigid_transform)
        return FittedOutfit(self, outfit, meshes, bones, chains)

    def _push_out(self, mesh: Mesh, positions: np.ndarray, triangles: np.ndarray, margin: float, kind: str):
        """Move vertices that ended up under the avatar's skin to just above it."""
        weld = geo.Weld(positions)
        average = geo.adjacency(weld.count, weld.triangles(triangles))
        original, _, _, _, _ = self.kk_surface.signed(mesh.positions[weld.first])
        current = positions[weld.first].copy()
        surface = self.av_surface
        first_inside = None
        for _ in range(4):
            signed, _, normal, _, _ = surface.signed(current)
            need = np.where((signed < margin) & (signed > -0.04) & (original > -0.02), margin - signed, 0.0)
            if kind == "hair":
                need = np.where(original > 0.0, need, 0.0)
            if first_inside is None:
                first_inside = int((need > margin).sum())
            if not need.any():
                break
            spread = np.maximum(need, geo.smooth(need, average, 3))
            current = current + spread[:, None] * normal
        signed, _, _, _, _ = surface.signed(current)
        left = int(((signed < 0) & (signed > -0.04) & (original > -0.02)).sum())
        return weld.up(current), {"under_skin_before": first_inside or 0, "under_skin_after": left}

    # ---- 6. skinning ---------------------------------------------------------------------------

    def _skin(self, outfit: OutfitPass, mesh: Mesh, positions: np.ndarray, triangles: np.ndarray, rigid: bool, kind: str):
        n = len(positions)
        joints, weights = mesh.joints, np.where(mesh.weights > 1e-4, mesh.weights, 0.0)
        weights = weights / np.maximum(weights.sum(1, keepdims=True), 1e-12)
        used = np.unique(joints[weights > 0])
        kept = [j for j in used if self._kept(outfit, mesh.skin_joints[j])]
        converted = [j for j in used if j not in set(kept)]
        columns: dict[str, np.ndarray] = {}
        rows = np.arange(n)
        for j in kept:
            column = np.zeros(n)
            for k in range(joints.shape[1]):
                column += np.where(joints[:, k] == j, weights[:, k], 0.0)
            columns["KK_" + mesh.skin_joints[j]] = column
        if converted:
            nodes = self.profile.nodes
            mass = np.zeros(n)
            table: dict[int, np.ndarray] = {}
            segment_weight = np.zeros((n, len(SEGMENTS)))
            for j in converted:
                column = np.zeros(n)
                for k in range(joints.shape[1]):
                    column += np.where(joints[:, k] == j, weights[:, k], 0.0)
                mass += column
                node = self._avatar_node_for(outfit, mesh.skin_joints[j])
                table[node] = table.get(node, 0) + column
                segment_weight[:, self.kk_bone_segment.get(mesh.skin_joints[j], 0)] += column
            has = mass > 1e-6
            # (b) the avatar body's own weights at the nearest point of its skin
            point, triangle, bary, distance = self.av_surface.closest(positions)
            corner = self.av_surface.triangles[triangle]                      # (n, 3)
            sampled: dict[int, np.ndarray] = {}
            for c in range(3):
                for k in range(self.av_bone_nodes.shape[1]):
                    node = self.av_bone_nodes[corner[:, c], k]
                    value = self.av_bone_weights[corner[:, c], k] * bary[:, c]
                    for unique in np.unique(node[value > 0]):
                        sampled[int(unique)] = sampled.get(int(unique), 0) + np.where(node == unique, value, 0.0)
            sampled_nodes = list(sampled)
            sampled_matrix = np.stack([sampled[i] for i in sampled_nodes], axis=1)
            sampled_matrix /= np.maximum(sampled_matrix.sum(1, keepdims=True), 1e-12)
            near = np.clip((0.05 - distance) / (0.05 - 0.012), 0.0, 1.0)
            near = near * near * (3 - 2 * near)
            own_segment = np.argmax(segment_weight, axis=1)
            sampled_segment = self.avatar_node_segment[np.array(sampled_nodes)][np.argmax(sampled_matrix, axis=1)]
            near = np.where(ALLOWED[own_segment, sampled_segment], near, 0.0)
            weld = geo.Weld(positions)
            average = geo.adjacency(weld.count, weld.triangles(triangles))
            near = weld.up(geo.smooth(weld.down(near), average, 4))
            table_nodes = list(table)
            table_matrix = np.stack([table[i] for i in table_nodes], axis=1)
            table_matrix /= np.maximum(table_matrix.sum(1, keepdims=True), 1e-12)
            all_nodes = sorted(set(sampled_nodes) | set(table_nodes))
            position_of = {node: i for i, node in enumerate(all_nodes)}
            body = np.zeros((n, len(all_nodes)))
            body[:, [position_of[i] for i in sampled_nodes]] += near[:, None] * sampled_matrix
            body[:, [position_of[i] for i in table_nodes]] += (1 - near)[:, None] * table_matrix
            body = weld.up(geo.smooth(weld.down(body), average, 2))
            body /= np.maximum(body.sum(1, keepdims=True), 1e-12)
            for i, node in enumerate(all_nodes):
                column = body[:, i] * mass
                if column.max() > 1e-4:
                    columns[f"avatar:{node}"] = column
        names = list(columns)
        matrix = np.stack([columns[k] for k in names], axis=1) if names else np.zeros((n, 0))
        # Four influences a vertex, the most Unity skins by default.
        if matrix.shape[1] > 4:
            order = np.argsort(-matrix, axis=1)[:, :4]
            pruned = np.zeros_like(matrix)
            pruned[rows[:, None], order] = matrix[rows[:, None], order]
            matrix = pruned
        matrix /= np.maximum(matrix.sum(1, keepdims=True), 1e-12)
        keep = matrix.max(axis=0) > 1e-4
        return [name for name, k in zip(names, keep) if k], matrix[:, keep]

    def _bones(self, outfit: OutfitPass, kept_used: set[str], rigid_transform: dict[str, np.ndarray]):
        wanted = {name[3:] for name in kept_used}
        chains = []
        for chain in outfit.chains:
            members = [chain["root"]] + [p["bone"] for p in chain["particles"]]
            members = [m for m in dict.fromkeys(members) if m in outfit.bones]
            if any(m in wanted for m in members) and all(self._kept(outfit, m) for m in members):
                wanted.update(members)
                chains.append(chain)
        # Parents before children.
        depth = {name: len(list(outfit.ancestors(name))) for name in wanted}
        ordered = sorted(wanted, key=lambda name: (depth[name], name))
        positions = np.array([outfit.bones[name].matrix[:3, 3] for name in ordered]) if ordered else np.zeros((0, 3))
        warped, maps = self.warp(positions, linear=True) if ordered else (positions, np.zeros((0, 3, 3)))
        bones: list[FittedBone] = []
        for i, name in enumerate(ordered):
            source = outfit.bones[name].matrix
            rotation = source[:3, :3] / np.maximum(np.linalg.norm(source[:3, :3], axis=0, keepdims=True), 1e-12)
            owner = next((a for a in [name] + list(outfit.ancestors(name)) if a in rigid_transform), None)
            matrix = np.eye(4)
            if owner is not None:
                transform = rigid_transform[owner]
                turn = transform[:3, :3] / np.cbrt(np.linalg.det(transform[:3, :3]))
                matrix[:3, :3] = turn @ rotation
                matrix[:3, 3] = geo.apply(transform, source[:3, 3][None])[0]
            else:
                u, _, vt = np.linalg.svd(maps[i])
                turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
                matrix[:3, :3] = turn @ rotation
                matrix[:3, 3] = warped[i]
            parent = next((a for a in outfit.ancestors(name) if a in wanted), None)
            bones.append(FittedBone("KK_" + name, "KK_" + parent if parent else None,
                                    self._avatar_node_for(outfit, name), matrix, name))
        return bones, chains


@dataclass
class FittedOutfit:
    fitter: Fitter
    outfit: OutfitPass
    meshes: list[FittedMesh]
    bones: list[FittedBone]
    chains: list[dict]
