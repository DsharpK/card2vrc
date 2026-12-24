"""Numbers for the sides of a sheet outfit, measured on a written recipe (so the same for any version of sheet.py).

    python scripts/dev_sheet3d_metrics.py <recipe folder>

Per layer mesh that lies on the body (trunk and legs; arms, feet, skirts and flat pieces are left out):
  torn      body triangles on the flank (normal within 45 deg of sideways; a leg's outer side only) that have NO cloth,
            in 1 cm height bands of the same limb and side where >= 90 % of the body triangles next to the flank on
            the front AND >= 90 % of those next to it on the back do have cloth (next to = turned 17-45 deg to that side). "Cloth" = a triangle of the layer lies on it and its texture is not transparent there.
  seam      where two triangles of the layer meet in space but not in the texture (two pictures/charts): the colour
            step across (mean |dRGB|, 0-255) and how often one side is cloth and the other transparent.
  streak    on flank triangles with cloth: mean |dRGB| between two texture samples 6 mm apart up-down ("v") and
            around the limb ("h"); the same on front-facing triangles as what the cloth's own pattern gives.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SUFFIXES = ("_skirt", "_hang", "_shoe")


def _texture(recipe: dict, material: str, cache: dict) -> np.ndarray | None:
    if material not in cache:
        path = recipe["materials"].get(material, {}).get("light")
        cache[material] = np.asarray(Image.open(path).convert("RGBA")).astype(np.float32) if path else None
    return cache[material]


def _sample(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    height, width = texture.shape[:2]
    column = np.clip((uv[:, 0] * width).astype(int), 0, width - 1)
    row = np.clip((uv[:, 1] * height).astype(int), 0, height - 1)
    return texture[row, column]


def measure(recipe_dir: str | Path, profile) -> dict:
    from kk2vrc.fit import SEGMENTS, Fitter

    recipe_dir = Path(recipe_dir)
    recipe = json.loads((recipe_dir / "recipe.json").read_text(encoding="utf-8"))
    fitter = Fitter.avatar_only(profile, log=lambda text: None)
    names = np.array(SEGMENTS)[fitter.av_vertex_segment]
    triangles = fitter.av_triangles[~fitter.av_is_head[fitter.av_triangles].any(axis=1)]
    first = names[triangles[:, 0]]
    group = np.full(len(triangles), -1)
    group[np.isin(first, ["torso"])] = 0
    group[np.isin(first, ["left_upper_leg", "left_lower_leg"])] = 1
    group[np.isin(first, ["right_upper_leg", "right_lower_leg"])] = 2
    corners = fitter.av_vertices[triangles]
    centre = corners.mean(axis=1)
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    normal = cross / np.maximum(2 * area[:, None], 1e-12)
    ankle = max(float(fitter.av["left_foot"][1]), float(fitter.av["right_foot"][1]))
    keep = (group >= 0) & (centre[:, 1] > ankle + 0.035)   # (a shoe, made otherwise, goes on to 3 cm over the ankle)
    triangles, group, centre, area, normal = triangles[keep], group[keep], centre[keep], area[keep], normal[keep]
    band = np.floor(centre[:, 1] / 0.01).astype(int)
    front, back = normal[:, 2] > 0.7, normal[:, 2] < -0.7
    # A flank is the trunk's left or right side or a leg's outer side; next to it lie the part of the front and the
    # part of the back that turn towards it (30-49 degrees from straight on).
    side = np.where(group == 0, np.sign(centre[:, 0]), np.where(group == 1, 1.0, -1.0))
    sideways = normal[:, 0] * side
    # (on the trunk only its outer sides: between the breasts and between the legs the skin also faces sideways)
    flank = (sideways > 0.7) & ((group != 0) | (np.abs(centre[:, 0]) > 0.05))
    beside_front = (sideways >= 0.3) & (sideways <= 0.7) & (normal[:, 2] > 0.5)
    beside_back = (sideways >= 0.3) & (sideways <= 0.7) & (normal[:, 2] < -0.5)
    key = (group * 2 + (side > 0)) * 1000 + band

    textures: dict = {}
    out = {"layers": {}, "total": {}}
    for entry in recipe["meshes"]:
        if entry["name"].endswith(SUFFIXES) or entry["kind"] != "clothes":
            continue
        stem = recipe_dir / entry["file"]
        positions = np.fromfile(f"{stem}.positions.f32", dtype=np.float32).reshape(-1, 3).astype(np.float64) * [-1, 1, 1]
        uv = np.fromfile(f"{stem}.uv0.f32", dtype=np.float32).reshape(-1, 2).astype(np.float64)
        uv[:, 1] = 1 - uv[:, 1]
        faces = np.concatenate([np.fromfile(f"{stem}.triangles_{s}.i32", dtype=np.int32).reshape(-1, 3) for s in range(len(entry["submeshes"]))])
        faces = faces[:, [0, 2, 1]]
        texture = _texture(recipe, entry["submeshes"][0]["material"], textures)
        if texture is None or not len(faces):
            continue
        p = positions[faces]
        c = p.mean(axis=1)
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        t = uv[faces]
        inner = [t.mean(axis=1)] + [(t.mean(axis=1) + t[:, k]) / 2 for k in range(3)]
        alpha = np.mean([_sample(texture, point)[:, 3] for point in inner], axis=0) / 255.0
        cloth = alpha >= 0.5
        tree = cKDTree(c)
        distance, nearest = tree.query(centre, distance_upper_bound=0.014)
        found = np.isfinite(distance)
        nearest = np.where(found, nearest, 0)
        found &= (n[nearest] * normal).sum(axis=1) > 0.3
        has = found & cloth[nearest]

        # torn
        torn = torn_of = 0
        torn_area = 0.0
        bands = 0
        for k in np.unique(key):
            here = key == k
            f, b, s = here & beside_front, here & beside_back, here & flank
            if area[f].sum() < 1e-5 or area[b].sum() < 1e-5 or not s.any():
                continue
            if (area[f] * has[f]).sum() / area[f].sum() >= 0.9 and (area[b] * has[b]).sum() / area[b].sum() >= 0.9:
                bands += 1
                torn_of += int(s.sum())
                torn += int((s & ~has).sum())
                torn_area += float(area[s & ~has].sum())
        # seams
        rounded = np.round(positions * 20000).astype(np.int64)
        _, same = np.unique(rounded, axis=0, return_inverse=True)
        same = same.ravel()
        edges = {}
        for local in ((0, 1), (1, 2), (2, 0)):
            a, b = same[faces[:, local[0]]], same[faces[:, local[1]]]
            low, high = np.minimum(a, b), np.maximum(a, b)
            for index, pair in enumerate(zip(low.tolist(), high.tolist())):
                edges.setdefault(pair, []).append((index, local))
        steps, mismatch, seams = [], 0, 0
        pairs_a, pairs_b = [], []
        for pair, users in edges.items():
            if len(users) != 2:
                continue
            (ta, la), (tb, lb) = users
            if {int(faces[ta, la[0]]), int(faces[ta, la[1]])} == {int(faces[tb, lb[0]]), int(faces[tb, lb[1]])}:
                continue   # the same vertices: no seam in the texture
            third_a = 3 - la[0] - la[1]
            third_b = 3 - lb[0] - lb[1]
            pairs_a.append(0.425 * (t[ta, la[0]] + t[ta, la[1]]) + 0.15 * t[ta, third_a])
            pairs_b.append(0.425 * (t[tb, lb[0]] + t[tb, lb[1]]) + 0.15 * t[tb, third_b])
        if pairs_a:
            one, two = _sample(texture, np.array(pairs_a)), _sample(texture, np.array(pairs_b))
            solid_a, solid_b = one[:, 3] >= 128, two[:, 3] >= 128
            seams = len(one)
            mismatch = int((solid_a != solid_b).sum())
            both = solid_a & solid_b
            steps = np.abs(one[both, :3] - two[both, :3]).mean(axis=1)
        # streaks
        def energy(which: np.ndarray) -> tuple[float, float, int]:
            index = nearest[which & has]
            if len(index) < 5:
                return 0.0, 0.0, 0
            index = np.unique(index)
            nn, cc, pp, tt = n[index], c[index], p[index], t[index]
            up = np.array([0.0, 1.0, 0.0]) - nn * nn[:, 1:2]
            up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
            around = np.cross(nn, up)
            e1, e2 = pp[:, 1] - pp[:, 0], pp[:, 2] - pp[:, 0]
            result = []
            for direction in (up, around):
                values = []
                for sign in (-1.0, 1.0):
                    d = cc + direction * 0.003 * sign - pp[:, 0]
                    g11, g12, g22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
                    r1, r2 = (d * e1).sum(1), (d * e2).sum(1)
                    det = np.maximum(g11 * g22 - g12 * g12, 1e-18)
                    b1, b2 = (g22 * r1 - g12 * r2) / det, (g11 * r2 - g12 * r1) / det
                    point = tt[:, 0] + b1[:, None] * (tt[:, 1] - tt[:, 0]) + b2[:, None] * (tt[:, 2] - tt[:, 0])
                    values.append(_sample(texture, point))
                solid = (values[0][:, 3] >= 128) & (values[1][:, 3] >= 128)
                result.append(float(np.abs(values[0][solid, :3] - values[1][solid, :3]).mean()) if solid.any() else 0.0)
            return result[0], result[1], len(index)

        flank_v, flank_h, flank_count = energy(flank)
        front_v, front_h, front_count = energy(front | back)
        out["layers"][entry["name"]] = {
            "triangles": int(len(faces)), "bands_with_front_and_back": bands,
            "flank_triangles": torn_of, "torn": torn, "torn_cm2": round(torn_area * 1e4, 1),
            "seam_edges": seams, "seam_alpha_mismatch": mismatch,
            "seam_step": round(float(np.mean(steps)), 1) if len(steps) else 0.0,
            "seam_step_p90": round(float(np.percentile(steps, 90)), 1) if len(steps) else 0.0,
            "flank_streak_v": round(flank_v, 1), "flank_streak_h": round(flank_h, 1), "flank_sampled": flank_count,
            "front_back_v": round(front_v, 1), "front_back_h": round(front_h, 1),
        }
    layers = out["layers"].values()
    out["total"] = {
        "flank_triangles": sum(l["flank_triangles"] for l in layers), "torn": sum(l["torn"] for l in layers),
        "torn_cm2": round(sum(l["torn_cm2"] for l in layers), 1),
        "seam_edges": sum(l["seam_edges"] for l in layers), "seam_alpha_mismatch": sum(l["seam_alpha_mismatch"] for l in layers),
        "seam_step": round(sum(l["seam_step"] * l["seam_edges"] for l in layers) / max(sum(l["seam_edges"] for l in layers), 1), 1),
        "flank_streak_v": round(sum(l["flank_streak_v"] * l["flank_sampled"] for l in layers) / max(sum(l["flank_sampled"] for l in layers), 1), 1),
        "flank_streak_h": round(sum(l["flank_streak_h"] * l["flank_sampled"] for l in layers) / max(sum(l["flank_sampled"] for l in layers), 1), 1),
    }
    return out


def lines(numbers: dict) -> list[str]:
    text = [f"{'layer':22s} {'tris':>6s} {'flank':>6s} {'torn':>5s} {'cm2':>6s} | {'seams':>6s} {'a-mis':>5s} {'step':>5s} {'p90':>5s} | "
            f"{'flank v':>7s} {'h':>5s} | {'f/b v':>5s} {'h':>5s}"]
    for name, l in numbers["layers"].items():
        text.append(f"{name[:22]:22s} {l['triangles']:6d} {l['flank_triangles']:6d} {l['torn']:5d} {l['torn_cm2']:6.1f} | "
                    f"{l['seam_edges']:6d} {l['seam_alpha_mismatch']:5d} {l['seam_step']:5.1f} {l['seam_step_p90']:5.1f} | "
                    f"{l['flank_streak_v']:7.1f} {l['flank_streak_h']:5.1f} | {l['front_back_v']:5.1f} {l['front_back_h']:5.1f}")
    t = numbers["total"]
    text.append(f"TOTAL torn {t['torn']} of {t['flank_triangles']} flank triangles ({t['torn_cm2']} cm2); seam edges {t['seam_edges']}, "
                f"alpha mismatch {t['seam_alpha_mismatch']}, colour step {t['seam_step']}; flank streak v {t['flank_streak_v']} h {t['flank_streak_h']}")
    return text


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from kk2vrc.profile import Profile

    folder = Path(sys.argv[1])
    recipe = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
    result = measure(folder, Profile(ROOT / "profiles" / recipe["profile"]))
    print("\n".join(lines(result)))
