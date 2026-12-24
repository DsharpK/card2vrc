"""Bend the avatar's joints and see whether the fitted clothes still cover its skin.

The avatar's body and every fitted piece are posed here with the same bone weights Unity will use
(linear blend skinning), so what is measured is what will be seen. Two things are measured per pose:

* skin that comes through: body vertices that a piece covered at rest and that now lie above it,
  with no other piece over them;
* how well a tight piece follows the body: how much its distance to the skin changes while the
  joint bends (a glove that does not follow the fingers shows up here).

repair() uses the same poses to move cloth out of the skin where it can, before anything is measured
for the report.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import cover, geometry as geo
from .fit import FittedMesh, FittedOutfit

FINGERS = ("index", "middle", "ring", "little")
DEPTH = 0.001        # skin this far above the cloth counts as coming through
CLEAR = 0.0004   # standing still, skin this close under the cloth counts as touching it
NEAR = 0.02          # ... if the cloth is this close under it
TIGHT = 0.008        # cloth this close to the skin at rest should stay with it
FOLD = 0.004         # skin with body this close above it lies inside a fold (back of a bent knee): nobody sees it


def _sides(left: dict) -> dict:
    """A pose given for the left side, mirrored to the right. Angles about Y and Z change sign."""
    pose = {}
    for bone, (axis, angle) in left.items():
        pose["left_" + bone] = (axis, angle)
        pose["right_" + bone] = (axis, angle if axis == "x" else -angle)
    return pose


def _fist(curl: float) -> dict:
    left = {}
    for finger in FINGERS:
        for phalanx in ("proximal", "intermediate", "distal"):
            left[f"{finger}_{phalanx}"] = ("z", -curl)
    return _sides(left)


# Axes are those of the avatar standing in a T pose: X to its left, Y up, Z forward.
POSES: list[tuple[str, str, dict]] = [
    ("rest", "기본 자세", {}),
    ("arms_down", "팔 내리기", _sides({"upper_arm": ("z", -70)})),
    ("arms_forward", "팔 앞으로", _sides({"upper_arm": ("y", -80)})),
    ("arms_up", "팔 들기", _sides({"upper_arm": ("z", 60)})),
    ("elbow", "팔꿈치 굽히기", _sides({"lower_arm": ("y", -100)})),
    ("wrist", "손목 꺾기", {"left_hand": ("z", -50), "right_hand": ("z", -50)}),
    ("fist", "주먹 쥐기", _fist(75)),
    ("knee", "무릎 굽히기", {"left_lower_leg": ("x", 100), "right_lower_leg": ("x", 100)}),
    ("sit", "앉기", {"left_upper_leg": ("x", -85), "right_upper_leg": ("x", -85),
                    "left_lower_leg": ("x", 85), "right_lower_leg": ("x", 85)}),
    ("spread", "다리 벌리기", _sides({"upper_leg": ("z", 35)})),
    ("ankle", "발목 꺾기", {"left_foot": ("x", 30), "right_foot": ("x", -25)}),
    ("neck", "고개 돌리기", {"neck": ("y", 20), "head": ("y", 40)}),
    ("nod", "고개 숙이기", {"neck": ("x", 15), "head": ("x", 25)}),
    ("bow", "허리 숙이기", {"spine": ("x", 30), "chest": ("x", 25)}),
    ("twist", "허리 비틀기", {"spine": ("y", 25), "chest": ("y", 25)}),
]
AXES = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}


def _rotation(axis: np.ndarray, degrees: float, pivot: np.ndarray) -> np.ndarray:
    angle = np.radians(degrees)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    r = np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                  [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                  [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])
    matrix = np.eye(4)
    matrix[:3, :3] = r
    matrix[:3, 3] = pivot - r @ pivot
    return matrix


def node_moves(profile, pose: dict) -> np.ndarray:
    """For every avatar node, the motion the pose gives it (4x4, identity where nothing moves)."""
    own = {}
    for bone, (axis, angle) in pose.items():
        node = profile.humanoid.get(bone)
        if node is not None:
            own[node] = _rotation(AXES[axis], angle, profile.position(node))
    moves = np.tile(np.eye(4), (len(profile.nodes), 1, 1))
    done = np.zeros(len(profile.nodes), dtype=bool)

    def solve(node: int) -> np.ndarray:
        if not done[node]:
            parent = profile.nodes[node]["parent"]
            base = solve(parent) if parent >= 0 else np.eye(4)
            moves[node] = base @ own[node] if node in own else base
            done[node] = True
        return moves[node]

    for node in range(len(profile.nodes)):
        solve(node)
    return moves


def _skin(positions: np.ndarray, matrices: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """matrices (B, 4, 4), weights (N, B) -> posed positions."""
    homogeneous = np.concatenate([positions, np.ones((len(positions), 1))], axis=1)
    out = np.zeros((len(positions), 3))
    for bone in np.nonzero(weights.any(axis=0))[0]:
        w = weights[:, bone]
        rows = w > 0
        out[rows] += w[rows, None] * (homogeneous[rows] @ matrices[bone].T)[:, :3]
    return out


@dataclass
class Verification:
    poses: list[dict] = field(default_factory=list)   # {"key", "label", "meshes": {name: {"through", "depth_mm", "follow_mm", "grade"}}}
    covered: dict[str, int] = field(default_factory=dict)          # body vertices each piece covers at rest
    through: dict[str, np.ndarray] = field(default_factory=dict)   # piece -> body vertices that came through in any pose
    worst: dict[str, dict] = field(default_factory=dict)           # piece -> its worst pose
    repaired: dict[str, float] = field(default_factory=dict)       # piece -> furthest a vertex was moved, mm
    improved: dict[str, tuple] = field(default_factory=dict)       # piece -> (score before, score after) of a kept repair
    touching: dict[str, dict] = field(default_factory=dict)        # piece -> skin at or above the cloth standing still
    cleared: dict[str, list] = field(default_factory=dict)         # piece -> [spots above before, after] the rest-pose step

    def summary(self) -> dict:
        """What goes into the recipe and the report (no arrays)."""
        return {"poses": self.poses, "covered": self.covered, "worst": self.worst, "repaired": self.repaired,
                "improved": {name: list(pair) for name, pair in self.improved.items()}, "touching": self.touching, "cleared": self.cleared}

    def bad(self) -> list[str]:
        return [name for name, worst in self.worst.items() if worst["grade"] == "bad"]


RANK = {"ok": 0, "minor": 1, "bad": 2}


def grade(entry: dict, covered: int) -> str:
    """'ok' | 'minor' | 'bad' for one piece in one pose."""
    count, depth = entry.get("through", 0), entry.get("depth_mm", 0.0)
    follow = entry.get("follow_mm", 0.0)
    if (count >= max(25, 0.03 * covered) and depth >= 3.0) or (count >= 8 and depth >= 8.0) or follow >= 12.0:
        return "bad"
    if (count >= 8 and depth >= 1.5) or follow >= 6.0:
        return "minor"
    return "ok"


class PoseLab:
    """One fitted outfit and the avatar, ready to be posed."""

    def __init__(self, fitted: FittedOutfit):
        self.fitted = fitted
        fitter = self.fitter = fitted.fitter
        self.profile = fitter.profile
        self.body = fitter.av_vertices
        self.node_count = len(self.profile.nodes)
        count = len(self.body)
        self.body_weights = np.zeros((count, self.node_count))
        np.add.at(self.body_weights, (np.repeat(np.arange(count), fitter.av_bone_nodes.shape[1]), fitter.av_bone_nodes.ravel()),
                  fitter.av_bone_weights.ravel())
        hang = {bone.name: bone for bone in fitted.bones}

        def avatar_node(name: str) -> int:
            if name.startswith("avatar:"):
                return int(name[7:])
            bone = hang[name]
            while bone.parent is not None:
                bone = hang[bone.parent]
            return bone.avatar_parent

        self._settle_layers()
        body_rows = np.nonzero(~fitter.av_is_head)[0]
        self.pieces = []
        for mesh in fitted.meshes:
            if mesh.kind != "clothes" or mesh.rigid or mesh.stats.get("flat"):   # flat pieces beside the body cover no skin
                continue
            low, high = mesh.positions.min(0) - NEAR, mesh.positions.max(0) + NEAR
            near = body_rows[np.all((self.body[body_rows] >= low) & (self.body[body_rows] <= high), axis=1)]
            if not len(near):
                continue
            # Skin under a cut-out part of the texture is meant to be seen: not this piece's business.
            rows = near[cover.covers(mesh, fitter.bundle, self.body[near], fitter.av_normals[near], solid_only=False, drawn=True)]
            is_row = np.zeros(len(self.body), dtype=bool)
            is_row[rows] = True
            faces = fitter.av_triangles[is_row[fitter.av_triangles].all(axis=1)]
            nodes = np.array([avatar_node(name) for name in mesh.bone_names])
            weights = np.zeros((len(mesh.positions), self.node_count))
            np.add.at(weights, (np.repeat(np.arange(len(mesh.positions)), len(nodes)), np.tile(nodes, len(mesh.positions))),
                      mesh.weights.ravel())
            sway = [i for i, name in enumerate(mesh.bone_names) if not name.startswith("avatar:")]
            loose = mesh.weights[:, sway].sum(axis=1) >= 0.3 if sway else np.zeros(len(mesh.positions), dtype=bool)
            triangles = np.concatenate([p.indices for p in mesh.primitives])
            weld = geo.Weld(mesh.positions)
            # Vertices on the cloth's open edges (a cuff, a fingerless glove's end, an open toe).
            welded = np.sort(weld.triangles(triangles), axis=1)
            sides = np.concatenate([welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [0, 2]]])
            pairs, times = np.unique(sides, axis=0, return_counts=True)
            on_edge = np.zeros(weld.count, dtype=bool)
            on_edge[pairs[times == 1].ravel()] = True
            offset = mesh.game_offset if mesh.game_offset is not None else np.full(len(mesh.positions), 0.002)
            self.pieces.append({
                "mesh": mesh, "triangles": triangles, "rows": rows, "faces": faces, "weights": weights, "loose": loose, "weld": weld,
                "average": geo.adjacency(weld.count, weld.triangles(triangles)),
                # How far over the skin a vertex should at least be: what it had in the game, within reason.
                "target": np.clip(offset * 0.7, 0.001, 0.006), "was_outside": offset > -0.003,
                "start": mesh.positions.copy(), "on_edge": on_edge[weld.inverse],
            })

        self._rooms()
        self._hidden()

    def _rooms(self) -> None:
        """A piece worn under another one may only move as far as the gap between them (as they are now)."""
        fitter = self.fitter
        surfaces = {id(piece): geo.Surface(piece["mesh"].positions, piece["triangles"]) for piece in self.pieces}
        for piece in self.pieces:
            mesh = piece["mesh"]
            room = np.full(len(mesh.positions), np.inf)
            _, _, outward, _, _ = fitter.av_surface.signed(mesh.positions)
            for other in self.pieces:
                above = other["mesh"]
                if above is mesh or np.any(above.positions.min(0) > mesh.positions.max(0) + NEAR) \
                        or np.any(above.positions.max(0) < mesh.positions.min(0) - NEAR):
                    continue
                point, _, _, distance = surfaces[id(other)].closest(mesh.positions, k=6)
                over = (np.einsum("ni,ni->n", point - mesh.positions, outward) > 0.3 * distance) & (distance < 0.03)
                if over.any():
                    # Where the piece above is not drawn (a cut-out part of its texture) it limits nothing.
                    over[over] = cover.covers(above, fitter.bundle, mesh.positions[over], outward[over], solid_only=False, drawn=True)
                room[over] = np.minimum(room[over], distance[over])
            piece["room"] = np.maximum(room - 0.0007, 0.0)

    def _hidden(self) -> None:
        """Per piece: the probes whose skin cannot be seen even if it is above this piece's nearest surface,
        because solid cloth lies further out: another piece, or this piece's own outer side (the foot in a
        shoe is above the insole and still inside the shoe)."""
        fitter = self.fitter
        normals = fitter.av_normals
        surfaces = {id(piece): geo.Surface(piece["mesh"].positions, piece["triangles"]) for piece in self.pieces}
        for piece in self.pieces:
            probes, probe_normals = self._probes(piece, self.body, normals)
            hidden = np.zeros(len(probes), dtype=bool)
            if len(probes):
                for other in self.pieces:
                    if other is piece:
                        continue
                    above = other["mesh"]
                    if np.any(above.positions.min(0) > probes.max(0) + NEAR) or np.any(above.positions.max(0) < probes.min(0) - NEAR):
                        continue
                    point, _, _, distance = surfaces[id(other)].closest(probes, k=6)
                    outside = (np.einsum("ni,ni->n", point - probes, probe_normals) > 0.0005) & (distance < NEAR)
                    if outside.any():
                        outside[outside] = cover.covers(above, fitter.bundle, probes[outside], probe_normals[outside])
                    hidden |= outside
                if cover.solid(piece["mesh"], fitter.bundle):
                    for step in (0.004, 0.008, 0.014):
                        further = probes + probe_normals * step
                        point, _, _, distance = surfaces[id(piece)].closest(further, k=6)
                        along = np.einsum("ni,ni->n", point - further, probe_normals)
                        hidden |= (along > 0.6 * distance) & (along > 0.002) & (distance < 0.03)
            piece["hidden"] = hidden

    def _settle_layers(self) -> None:
        """Fitting moved every piece out of the avatar's skin on its own. Where another piece is worn over
        it (a sock in a shoe), that may have pushed it through the outer one; there it only keeps as much
        of the move as fits under the outer piece. Skin under a shoe is not seen, a sock through it is."""
        clothes = [m for m in self.fitted.meshes if m.kind == "clothes" and not m.rigid and m.unpushed is not None]
        surfaces = {m.name: geo.Surface(m.positions, np.concatenate([p.indices for p in m.primitives])) for m in clothes}
        opaque = {m.name: cover.solid(m, self.fitter.bundle) for m in clothes}
        for mesh in clothes:
            shift = mesh.positions - mesh.unpushed
            length = np.linalg.norm(shift, axis=1)
            rows = np.nonzero(length > 3e-4)[0]
            if not len(rows):
                continue
            start = mesh.unpushed[rows]
            _, _, outward, _, _ = self.fitter.av_surface.signed(start)
            room = np.full(len(rows), np.inf)
            for other in clothes:
                if other is mesh or np.any(other.positions.min(0) > start.max(0) + NEAR) \
                        or np.any(other.positions.max(0) < start.min(0) - NEAR) or not opaque[other.name]:
                    continue
                point, _, _, distance = surfaces[other.name].closest(start, k=6)
                above = (np.einsum("ni,ni->n", point - start, outward) > 0.3 * distance) & (distance < 0.03)
                # Only a piece that was also over it in the game counts: then the order is the game's own.
                if mesh.game_offset is not None and other.game_offset is not None:
                    above &= np.median(other.game_offset) > np.median(mesh.game_offset)
                room[above] = np.minimum(room[above], distance[above])
            keep = np.clip((room - 0.0007) / length[rows], 0.0, 1.0)
            limited = keep < 0.999
            if limited.any():
                mesh.positions = mesh.positions.copy()
                mesh.positions[rows[limited]] = mesh.unpushed[rows[limited]] + shift[rows[limited]] * keep[limited, None]
                mesh.stats["kept_under_other_clothes"] = int(limited.sum())

    def _pose(self, pose: dict):
        moves = node_moves(self.profile, pose)
        moved = np.abs(moves - np.eye(4)).reshape(self.node_count, -1).max(axis=1) > 1e-9
        fitter = self.fitter
        if not pose:
            return moves, moved, self.body, fitter.av_normals, fitter.av_surface
        posed = _skin(self.body, moves, self.body_weights)
        normals = geo.vertex_normals(posed, fitter.av_triangles)
        return moves, moved, posed, normals, geo.Surface(posed, fitter.av_triangles, normals)

    @staticmethod
    def _probes(piece: dict, body: np.ndarray, normals: np.ndarray):
        """Where the skin is looked at under a piece: the body's vertices and the middles of its triangles
        (cloth is often coarser than the body, and skin comes through between vertices first)."""
        rows, faces = piece["rows"], piece["faces"]
        if not len(faces):
            return body[rows], normals[rows]
        middle = normals[faces].sum(axis=1)
        middle /= np.maximum(np.linalg.norm(middle, axis=1, keepdims=True), 1e-12)
        return np.concatenate([body[rows], body[faces].mean(axis=1)]), np.concatenate([normals[rows], middle])

    def touching(self) -> dict[str, dict]:
        """Standing still: how much of the covered skin is at or above the cloth, however little. Even a
        fraction of a millimetre shows as specks, so this is stricter than the pose check."""
        found = {}
        fitter = self.fitter
        for piece in self.pieces:
            mesh = piece["mesh"]
            if not len(piece["rows"]):
                continue
            probes, probe_normals = self._probes(piece, self.body, fitter.av_normals)
            point, _, _, distance = geo.Surface(mesh.positions, piece["triangles"]).closest(probes, k=8)
            along = np.einsum("ni,ni->n", probes - point, probe_normals)
            hit = (along > -CLEAR) & (distance < NEAR) & (np.abs(along) >= 0.5 * np.maximum(distance, 1e-9) - 1e-4) & ~piece["hidden"]
            if hit.any():
                hit[hit] = ~self._in_fold(fitter.av_surface, probes[hit], probe_normals[hit])
            found[mesh.name] = {"spots": int(hit.sum()), "above": int((hit & (along > 0)).sum()),
                                "highest_mm": round(float(along[hit].max()) * 1000, 2) if hit.any() else 0.0}
        return found

    def clear_rest(self, rounds: int = 3, names: set[str] | None = None) -> dict[str, tuple[int, int]]:
        """First step: standing still, no skin may touch the cloth from below. Repeats the rest-pose repair on
        every piece and keeps, per piece, the round that left the least skin showing (between separate toes a
        sock can go back and forth for ever). Returns {piece: (spots above before, after)} where that changed."""
        before = self.touching()

        def rank(entry: dict) -> tuple:
            return entry["above"], entry["spots"]

        best = {piece["mesh"].name: (rank(before.get(piece["mesh"].name, {"above": 0, "spots": 0})), piece["mesh"].positions.copy())
                for piece in self.pieces}
        everything = {(piece["mesh"].name, "rest") for piece in self.pieces if names is None or piece["mesh"].name in names}
        for _ in range(rounds):
            if not any(best[name][0] != (0, 0) for name, _ in everything):
                break
            self._rooms()
            self.repair(everything)
            now = self.touching()
            for piece in self.pieces:
                name = piece["mesh"].name
                score = rank(now.get(name, {"above": 0, "spots": 0}))
                if score < best[name][0]:
                    best[name] = (score, piece["mesh"].positions.copy())
        for piece in self.pieces:
            piece["mesh"].positions = best[piece["mesh"].name][1]
            if names is None:
                piece["base"] = piece["mesh"].positions.copy()
        self._rooms()
        after = self.touching()
        return {name: (before[name]["above"], after[name]["above"]) for name in before if before[name]["above"] != after[name]["above"]}

    @staticmethod
    def _in_fold(surface: geo.Surface, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        if not len(points):
            return np.zeros(0, dtype=bool)
        signed, _, _, _, _ = surface.signed(points + normals * FOLD)
        return signed < 0

    def repair(self, wanted: set[tuple[str, str]]) -> None:
        """Move cloth out of the skin, as far as that can be done without spoiling its shape.

        wanted: (piece name, pose key) pairs to work on."""
        for _ in range(1):
            moved_any = False
            for key, _, pose in POSES:
                if not any(pose_key == key for _, pose_key in wanted):
                    continue
                moves, moved_nodes, body, normals, body_surface = self._pose(pose)
                limit = 0.01 if not pose else 0.006
                for piece in self.pieces:
                    mesh = piece["mesh"]
                    if (mesh.name, key) not in wanted:
                        continue
                    active = piece["weights"][:, moved_nodes].sum(axis=1) > 0.01 if pose else np.ones(len(mesh.positions), dtype=bool)
                    if not active.any():
                        continue
                    positions = _skin(mesh.positions, moves, piece["weights"]) if pose else mesh.positions
                    need = np.zeros(len(positions))
                    direction = np.zeros_like(positions)
                    allowed = ~piece["loose"] & piece["was_outside"]
                    # Skin above the cloth: lift the corners of the triangle under it.
                    rows = piece["rows"]
                    if len(rows):
                        surface = geo.Surface(positions, piece["triangles"])
                        probes, probe_normals = self._probes(piece, body, normals)
                        point, triangle, _, distance = surface.closest(probes, k=8)
                        along = np.einsum("ni,ni->n", probes - point, probe_normals)
                        corners = piece["triangles"][triangle]
                        target = piece["target"][corners].mean(axis=1)
                        short = along + target
                        hit = (short > 0) & (distance < NEAR) & (np.abs(along) >= 0.5 * np.maximum(distance, 1e-9) - 1e-4)
                        hit &= allowed[corners].all(axis=1) & active[corners].any(axis=1) & ~piece["hidden"]
                        if hit.any():
                            hit[hit] = ~self._in_fold(body_surface, probes[hit], probe_normals[hit])
                        for corner in range(3):
                            index = corners[hit, corner]
                            order = np.argsort(short[hit])  # the largest is written last
                            need[index[order]] = np.maximum(need[index[order]], short[hit][order])
                            direction[index[order]] = probe_normals[hit][order]
                    # Cloth vertices under the skin.
                    candidates = np.nonzero(allowed & active)[0]
                    if len(candidates):
                        signed, _, normal, _, _ = body_surface.signed(positions[candidates])
                        short = piece["target"][candidates] - signed
                        hit = (short > 0) & (signed > -0.03)
                        if hit.any():
                            hit[hit] = ~self._in_fold(body_surface, positions[candidates][hit], normal[hit])
                        bigger = hit & (short > need[candidates])
                        need[candidates[bigger]] = short[bigger]
                        direction[candidates[bigger]] = normal[bigger]
                    if not (need > 2e-4).any():
                        continue
                    weld = piece["weld"]
                    welded = np.zeros(weld.count)
                    np.maximum.at(welded, weld.inverse, np.minimum(need, limit))
                    spread = np.maximum(welded, geo.smooth(welded, piece["average"], 2))
                    step = geo.smooth(weld.down(direction), piece["average"], 2)
                    length = np.linalg.norm(step, axis=1, keepdims=True)
                    step = np.where(length > 1e-6, step / np.maximum(length, 1e-9), 0.0)
                    shift = weld.up(spread[:, None] * step)
                    shift[~allowed] = 0.0
                    if pose:
                        # The same move, seen from the rest pose.
                        linear = np.einsum("nb,bij->nij", piece["weights"], moves[:, :3, :3])
                        rows_moved = np.nonzero(np.abs(shift).sum(axis=1) > 0)[0]
                        shift[rows_moved] = np.linalg.solve(linear[rows_moved], shift[rows_moved][:, :, None])[:, :, 0]
                    # This step stays under whatever is worn over the piece; all steps together stay small.
                    step_length = np.linalg.norm(shift, axis=1, keepdims=True)
                    shift *= np.minimum(1.0, piece["room"][:, None] / np.maximum(step_length, 1e-9))
                    total = mesh.positions + shift - piece["start"]
                    far = np.linalg.norm(total, axis=1, keepdims=True)
                    total *= np.minimum(1.0, 0.012 / np.maximum(far, 1e-9))
                    mesh.positions = piece["start"] + total
                    moved_any = True
            if not moved_any:
                break

    def undo(self, names: set[str]) -> None:
        for piece in self.pieces:
            if piece["mesh"].name in names:
                piece["mesh"].positions = piece.get("base", piece["start"]).copy()

    def _note_moves(self) -> None:
        for piece in self.pieces:
            mesh = piece["mesh"]
            moved = np.linalg.norm(mesh.positions - piece["start"], axis=1)
            mesh.stats.pop("moved_in_poses_mm", None)
            mesh.stats.pop("moved_in_poses", None)
            if moved.max() > 5e-4:
                mesh.stats["moved_in_poses_mm"] = round(float(moved.max()) * 1000, 1)
                mesh.stats["moved_in_poses"] = int((moved > 5e-4).sum())

    def measure(self) -> Verification:
        self._note_moves()
        result = Verification()
        for piece in self.pieces:
            name = piece["mesh"].name
            result.covered[name] = int(len(piece["rows"]))
            result.through[name] = np.zeros(len(self.body), dtype=bool)
            if "moved_in_poses_mm" in piece["mesh"].stats:
                result.repaired[name] = piece["mesh"].stats["moved_in_poses_mm"]
        rest_distance = {}
        hidden_row = {}
        for piece in self.pieces:
            flags = np.zeros(len(self.body), dtype=bool)
            flags[piece["rows"]] = piece["hidden"][:len(piece["rows"])]
            hidden_row[piece["mesh"].name] = flags
        # Skin that is bare by design when standing stays so in every pose, also when a pose lays it over the cloth
        # (a fist: the thumb over the gloved palm). Bare by design: past a cloth's open edge (the fingers out of a
        # fingerless glove), or with the nearest cloth well away and not over it.
        bare = {}
        rest_normals = self.fitter.av_normals
        for piece in self.pieces:
            rows = piece["rows"]
            if len(rows):
                point, triangle, share, distance = geo.Surface(piece["mesh"].positions, piece["triangles"]).closest(self.body[rows], k=8)
                used = share > 1e-4
                past_end = (used.sum(axis=1) <= 2) & (piece["on_edge"][piece["triangles"][triangle]] | ~used).all(axis=1)
                outward = np.einsum("ni,ni->n", point - self.body[rows], rest_normals[rows])
                bare[piece["mesh"].name] = past_end | ((outward <= 0.3 * distance) & (distance > 0.005))
        for key, label, pose in POSES:
            moves, moved_nodes, body, normals, body_surface = self._pose(pose)
            depth_of, over, posed = {}, np.zeros(len(body), dtype=bool), {}
            for piece in self.pieces:
                mesh, rows = piece["mesh"], piece["rows"]
                positions = _skin(mesh.positions, moves, piece["weights"]) if pose else mesh.positions
                posed[mesh.name] = positions
                if not len(rows):
                    continue
                surface = geo.Surface(positions, piece["triangles"])
                point, triangle, share, distance = surface.closest(body[rows], k=8)
                along = np.einsum("ni,ni->n", body[rows] - point, normals[rows])
                facing = np.abs(along) >= 0.5 * np.maximum(distance, 1e-9)
                # Skin whose nearest cloth is the cloth's open edge lies past where the cloth ends (a fingertip
                # out of a fingerless glove): bare by design, not coming through.
                used = share > 1e-4
                past_end = (used.sum(axis=1) <= 2) & (piece["on_edge"][piece["triangles"][triangle]] | ~used).all(axis=1)
                under = (along > DEPTH) & (distance < NEAR) & facing & ~past_end & ~(bare[mesh.name] if pose else False)
                if under.any():
                    under[under] = ~self._in_fold(body_surface, body[rows][under], normals[rows][under])
                over[rows[(along <= DEPTH) & (distance < 2 * NEAR)]] = True
                depth_of[mesh.name] = (rows[under], along[under])
            entry = {"key": key, "label": label, "meshes": {}}
            for piece in self.pieces:
                mesh = piece["mesh"]
                active = piece["weights"][:, moved_nodes].sum(axis=1) > 0.01
                if pose and not active.any():
                    continue  # this pose does not move the piece
                rows, depth = depth_of.get(mesh.name, (np.zeros(0, dtype=int), np.zeros(0)))
                visible = ~over[rows] & ~hidden_row[mesh.name][rows]
                values = {"through": int(visible.sum()),
                          "depth_mm": round(float(depth[visible].max()) * 1000, 1) if visible.any() else 0.0}
                result.through[mesh.name][rows[visible]] = True
                if not pose:
                    rest_distance[mesh.name] = body_surface.signed(mesh.positions)[0]
                else:
                    rest = rest_distance[mesh.name]
                    tight = (np.abs(rest) < TIGHT) & active & ~piece["loose"]
                    if tight.sum() >= 20:
                        now, _, _, _, _ = body_surface.signed(posed[mesh.name][tight])
                        values["follow_mm"] = round(float(np.quantile(np.abs(now - rest[tight]), 0.95)) * 1000, 1)
                values["grade"] = grade(values, result.covered[mesh.name])
                entry["meshes"][mesh.name] = values
                worst = result.worst.get(mesh.name)
                if worst is None or (RANK[values["grade"]], values["through"]) > (RANK[worst["grade"]], worst["through"]):
                    result.worst[mesh.name] = dict(values, pose=label)
            result.poses.append(entry)
        return result


def _score(result: Verification, name: str) -> float:
    """How much skin comes through one piece, over all poses."""
    return sum(pose["meshes"][name]["through"] * max(pose["meshes"][name]["depth_mm"], 1.0)
               for pose in result.poses if name in pose["meshes"])


def before_touch(lab: "PoseLab", name: str) -> int:
    """Skin spots above a piece standing still, as it was after the rest-pose step."""
    if not hasattr(lab, "_rest_touch"):
        current = {piece["mesh"].name: piece["mesh"].positions for piece in lab.pieces}
        for piece in lab.pieces:
            piece["mesh"].positions = piece.get("base", piece["start"])
        lab._rest_touch = {key: entry["above"] for key, entry in lab.touching().items()}
        for piece in lab.pieces:
            piece["mesh"].positions = current[piece["mesh"].name]
    return lab._rest_touch.get(name, 0) + 2


def run(fitted: FittedOutfit, log=lambda text: None) -> Verification:
    """Pose check with repair: measure, move cloth out of the skin where that helps, measure again.

    A piece keeps its repair only if clearly less skin comes through it afterwards; otherwise it gets
    its fitted shape back. The result describes the outfit as it is when this returns."""
    lab = PoseLab(fitted)
    cleared = lab.clear_rest()
    before = lab.measure()
    wanted = {(name, pose["key"]) for pose in before.poses for name, entry in pose["meshes"].items() if entry["through"] >= 5}
    result = before
    if wanted:
        lab.repair(wanted)
        kept = {name for name, _ in wanted}
        lab.clear_rest(2, kept)  # what a pose moved must still clear the skin standing still
        for _ in range(4):
            # Pieces lie over each other, so undoing one can change what shows through another: check again.
            result = lab.measure()
            touching = lab.touching()
            worse = {name for name in kept if _score(result, name) > 0.8 * _score(before, name)
                     or touching.get(name, {}).get("above", 0) > before_touch(lab, name)}
            if not worse:
                break
            lab.undo(worse)
            kept -= worse
        else:
            result = lab.measure()
        result.improved = {name: (round(_score(before, name)), round(_score(result, name))) for name in sorted(kept)}
    result.cleared = {name: list(pair) for name, pair in cleared.items()}
    result.touching = lab.touching()
    for name, entry in result.touching.items():
        if entry["above"] >= 3 and name in result.worst and result.worst[name]["grade"] == "ok":
            result.worst[name] = dict(result.worst[name], grade="minor", pose="기본 자세 (닿음)")
    minor = [name for name, worst in result.worst.items() if worst["grade"] == "minor"]
    log(f"  pose check ({len(POSES)} poses, {len(lab.pieces)} pieces): {len(result.bad())} with skin coming through, "
        f"{len(minor)} minor, {len(result.improved)} improved by moving cloth")
    return result
