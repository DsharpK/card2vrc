"""Which skin do the clothes cover, and which of it could be hidden as a last resort.

Many avatars have blend shapes that shrink one body region away (toes, foot, lower leg...). Using
them changes the avatar's own body, so this module only proposes it: for a region whose skin still
comes through in the pose check (verify.py) and that one menu group's clothes cover completely, so
that nothing visible disappears. The user decides whether the proposals are applied.
"""
from __future__ import annotations

import numpy as np

from . import geometry as geo
from .fit import SEGMENT_INDEX, FittedMesh, FittedOutfit

REACH = 0.02          # cloth further than this from the skin does not count as covering it
FULL, TOES = 0.99, 0.5  # share of a region that must be covered; toes sit inside a shoe either way
THROUGH = 3            # body vertices of a region that must come through before hiding it is proposed
_alpha_cache: dict[str, np.ndarray | None] = {}


def _alpha(path: str | None) -> np.ndarray | None:
    """The texture's opacity, small enough to look up quickly. None when there is nothing to look up."""
    if not path:
        return None
    if path not in _alpha_cache:
        try:
            from PIL import Image
            with Image.open(path) as image:
                if "A" not in image.getbands():
                    _alpha_cache[path] = None
                else:
                    channel = image.getchannel("A")
                    channel.thumbnail((1024, 1024))
                    _alpha_cache[path] = np.asarray(channel, dtype=np.float32) / 255.0
        except Exception:  # noqa: BLE001 - an unreadable texture just means "assume opaque"
            _alpha_cache[path] = None
    return _alpha_cache[path]


def solid(mesh: FittedMesh, bundle) -> bool:
    """True if nothing can be seen through this piece (lace, fishnet and sheer cloth are not solid)."""
    for primitive in mesh.primitives:
        info = bundle.materials.get(primitive.material, {})
        if info.get("blend_mode", "opaque") != "alpha":
            continue
        texture = bundle.texture(primitive.material, "light") or bundle.texture(primitive.material, None)
        alpha = _alpha(str(bundle.folder / texture) if texture else None)
        if alpha is None:
            return False
        used = alpha[alpha > 0.02]
        if len(used) and np.median(used) < 0.98:
            return False
    return True


def covers(mesh: FittedMesh, bundle, points: np.ndarray, normals: np.ndarray, solid_only: bool = True,
           drawn: bool = False) -> np.ndarray:
    """For each skin point: does this mesh lie over it, without swaying? With solid_only, lace and other
    see-through cloth does not count. With drawn (and not solid_only), cloth counts wherever anything of it
    is drawn at all: only the cut-out parts of its texture do not."""
    triangles = np.concatenate([p.indices for p in mesh.primitives])
    owner = np.concatenate([np.full(len(p.indices), i) for i, p in enumerate(mesh.primitives)])
    surface = geo.Surface(mesh.positions, triangles)
    point, triangle, bary, distance = surface.closest(points, k=8)
    along = np.abs(np.einsum("ni,ni->n", point - points, normals)) / np.maximum(distance, 1e-9)
    # Straight above (or below) the skin, not beside it: skin in a slit next to a panel stays.
    covered = (distance <= REACH) & ((along >= 0.6) | (distance <= 0.004))
    sway = [i for i, name in enumerate(mesh.bone_names) if not name.startswith("avatar:")]
    if sway:
        loose = surface.interpolate(mesh.weights[:, sway].sum(axis=1), triangle, bary)
        covered &= loose < 0.3  # a skirt that swings away uncovers what is under it
    if not solid_only and not drawn:
        return covered
    uv = surface.interpolate(mesh.uvs[0], triangle, bary) if mesh.uvs else None
    for index, primitive in enumerate(mesh.primitives):
        mine = owner[triangle] == index
        if not mine.any():
            continue
        info = bundle.materials.get(primitive.material, {})
        blend = info.get("blend_mode", "opaque")
        if blend == "opaque":
            continue
        texture = bundle.texture(primitive.material, "light") or bundle.texture(primitive.material, None)
        alpha = _alpha(str(bundle.folder / texture) if texture else None)
        if alpha is None or uv is None:
            if blend != "cutout" and solid_only:
                covered &= ~mine  # see-through material with nothing to tell where it is solid
            continue
        height, width = alpha.shape
        x = np.clip((np.mod(uv[mine, 0], 1.0) * width).astype(int), 0, width - 1)
        y = np.clip((np.mod(uv[mine, 1], 1.0) * height).astype(int), 0, height - 1)
        if solid_only:
            solid = alpha[y, x] >= (0.5 if blend == "cutout" else 0.98)  # blended: only fully solid counts
        else:
            solid = alpha[y, x] >= (0.5 if blend == "cutout" else 0.06)
        rows = np.nonzero(mine)[0]
        covered[rows[~solid]] = False
    return covered


def plan(fitted: FittedOutfit, groups: list[dict], through: dict[str, np.ndarray]) -> list[dict]:
    """Adds "shrink_candidates": [{"mesh", "shape", "covered", "through"}] to the groups it concerns and
    returns all of them as [{"group", "label", "shape", ...}].

    through: piece name -> body vertices (fitter.av_vertices order) that came through it in some pose."""
    fitter = fitted.fitter
    profile, bundle = fitter.profile, fitter.bundle
    wanted = profile.config.get("shrink_shapes") or {}
    clothes = [m for m in fitted.meshes if m.kind == "clothes" and m.name in through]
    found: list[dict] = []
    if not wanted or not clothes:
        return found
    offset, offsets = 0, {}
    for name in profile.config["body_meshes"] + profile.config["head_meshes"]:
        offsets[name] = offset
        offset += len(profile.mesh(name).positions)
    toes = [SEGMENT_INDEX["left_toes"], SEGMENT_INDEX["right_toes"]]
    for body_name, shape_names in wanted.items():
        if body_name not in offsets:
            continue
        body = profile.mesh(body_name)
        first = offsets[body_name]
        index_of = {shape["name"]: i for i, shape in enumerate(body.shapes)}
        regions = {}
        for name in shape_names:
            if name in index_of:
                moved = np.linalg.norm(body.shape_delta(index_of[name]), axis=1) > 1e-5
                if moved.any():
                    regions[name] = moved
        if not regions:
            continue
        ids = np.nonzero(np.any(list(regions.values()), axis=0))[0]
        per_mesh = {mesh.name: covers(mesh, bundle, body.positions[ids], body.normals[ids]) for mesh in clothes}
        segment = fitter.av_vertex_segment[first:first + len(body.positions)]
        path = profile.nodes[profile.mesh_node(body_name)]["path"]
        for group in groups:
            members = [m for m in group["meshes"] if m in per_mesh]
            if not members:
                continue
            covered = np.zeros(len(body.positions), dtype=bool)
            covered[ids] = np.any([per_mesh[m] for m in members], axis=0)
            came = np.any([through[m][first:first + len(body.positions)] for m in members], axis=0)
            for name, region in regions.items():
                count = int(came[region].sum())
                if count < THROUGH:
                    continue
                share = float(covered[region].mean())
                needed = TOES if np.isin(segment[region], toes).mean() > 0.8 else FULL
                if share >= needed:
                    candidate = {"mesh": path, "shape": name, "covered": round(share, 3), "through": count}
                    group.setdefault("shrink_candidates", []).append(candidate)
                    found.append(dict(candidate, group=group["key"], label=group["label"]))
    return found


def apply(groups: list[dict]) -> int:
    """The user said yes: turn every proposal into a shape change. Returns how many."""
    count = 0
    for group in groups:
        if group.get("shrink_candidates"):
            group["shrink"] = [dict(c) for c in group["shrink_candidates"]]
            count += len(group["shrink"])
    return count


def question(proposals: list[dict]) -> str:
    """The text of the last-resort question, for the window and the command line."""
    lines = ["자세 검증(15개 포즈) 후에도 아바타 피부가 옷을 뚫고 나오는 곳이 남았습니다.", ""]
    seen = {}
    for p in proposals:
        seen.setdefault((p["outfit"], p["label"]), []).append(f"{p['shape']}({p['through']}곳)")
    for (outfit, label), shapes in seen.items():
        lines.append(f"  코디 {outfit} · {label}: {', '.join(shapes)}")
    lines += ["",
              "최후의 수단으로, 위 스위치가 켜져 있는 동안에만 아바타 소체의 해당 Shrink 키를 켜서",
              "옷에 완전히 가려지는 부위를 숨길 수 있습니다(MA Shape Changer, 아바타 파일은 수정하지 않음).",
              "", "Shrink 키를 사용할까요?"]
    return "\n".join(lines)
