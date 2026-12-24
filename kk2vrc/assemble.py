"""Decide how a fitted outfit is put together on the avatar: sway bones, colliders, menu toggles.

Everything here is a rule of thumb that the user can override; nothing in it needs the game or Unity.
"""
from __future__ import annotations

import re
import statistics

import numpy as np

from .fit import SEGMENT_INDEX, SEGMENT_PARENT, SEGMENTS, FittedOutfit

# Which avatar body parts a swaying chain may collide with, by where the chain hangs.
COLLIDE_WITH = {
    "head": ("head", "neck", "torso", "upper_arm"),
    "torso": ("torso", "upper_arm", "upper_leg"),
    "skirt": ("torso", "upper_leg", "lower_leg"),
    "limb": ("torso", "upper_arm", "lower_arm", "upper_leg", "lower_leg"),
}

MAX_COLLIDERS = 8
MAX_COLLIDER_RADIUS = 1.0  # metres. The game's floor is a ball of 100 m; nothing of a body is this big.
REACH_MARGIN = 0.05        # a chain may touch what lies this far beyond its length
# The joint a limb ends at. The game's limb colliders are as fat as the game's limbs.
LIMB_END = {"upper_arm": "lower_arm", "lower_arm": "hand", "upper_leg": "lower_leg", "lower_leg": "ankle"}
LIMB_SLACK = 0.005         # how far a limb collider may stand out of the avatar's limb
# A joint that rests inside a collider is pushed out on every step and its chain never hangs still.
REST_DEEPEST = 0.003       # deeper than this, the joint's radius is cut ...
REST_CLEAR = 0.001         # ... to stay this far out of the collider,
REST_INSIDE = 0.002        # or to nothing when its centre is this close to the collider or in it
POINT_RADIUS = 0.002       # the game keeps a particle without a radius out of colliders as a point; a PhysBone
                           # joint without a radius collides with nothing, so such a joint gets this much
SAME_COLLIDER = 0.015      # two colliders on one bone this close in place and size count as one
SKIRT_LIMIT = 70.0         # degrees a skirt bone may turn, whatever the game allows
NO_LIMIT = 179.0           # from here an angle limit limits nothing
# Values of a sway setting that may also be given per depth of the chain, as "<key>_by_depth".
BY_DEPTH = {"pull": "pull_by_depth", "spring": "spring_by_depth", "immobile": "immobile_by_depth",
            "radius": "radius_by_depth", "limit_angle": "limit_by_depth"}

CLOTHES_NAMES = [  # game naming habits -> label
    (r"glove", "장갑"), (r"shoes|boots|sandal", "신발"), (r"panst|pantyhose|tights", "스타킹"),
    (r"socks|sox|stocking", "양말"), (r"shorts|panty|pants_u", "속옷 하의"), (r"bra", "속옷 상의"),
    (r"skirt|bot|pants", "하의"), (r"top|jacket|shirt|jumper|dress|coat|sailor|blazer", "상의"),
]
HEAD_ACCESSORY_WORDS = r"mimi|ear|horn|tsuno|hat|cap|crown|tiara|ribbon|kanzashi|megane|glass|hachimaki|mask|halo"
TAIL_WORDS = r"tail|sippo|shippo"


def _plain(segment: str) -> str:
    return segment.replace("left_", "").replace("right_", "")


def _clean(name: str) -> str:
    name = re.sub(r"^(cf_|ca_|acs_|CTA_)?(o_|O_|on_|m_)?", "", name)
    return re.sub(r"(_\d+|_[a-z])$", "", name) or name


def _arm_side(segment: str) -> str | None:
    """"left" or "right" for a body part that swings with that arm."""
    while segment is not None:
        if segment.endswith("_upper_arm"):
            return segment.split("_")[0]
        segment = SEGMENT_PARENT[segment]
    return None


def _limb_thickness(fitter, segment: str, centre: np.ndarray, axis: np.ndarray, reach: float, capsule: bool) -> float | None:
    """How thick the avatar's arm or leg is beside a collider on it: the distance from the collider's axis
    that nine tenths of the limb's skin beside the collider stay within. None off the limbs."""
    part = _plain(segment)
    if part not in LIMB_END:
        return None
    if not capsule:
        # A ball has no axis of its own: measure around the limb's.
        start, end = fitter.av.get(segment), fitter.av.get(segment.replace(part, LIMB_END[part]))
        if start is None or end is None:
            return None
        axis = (end - start) / max(np.linalg.norm(end - start), 1e-9)
    skin = fitter.av_vertices[(fitter.av_vertex_segment == SEGMENT_INDEX[segment]) & ~fitter.av_is_head]
    away = skin - centre
    along = away @ axis
    beside = np.abs(along) <= reach
    if beside.sum() < 12:
        return None
    return float(np.quantile(np.linalg.norm(away[beside] - np.outer(along[beside], axis), axis=1), 0.9))


def _ends(collider: dict) -> tuple[np.ndarray, np.ndarray]:
    """The two ends of a collider's middle line (the same point twice for a ball), in Unity root space."""
    centre, axis = np.array(collider["position"]), np.array(collider["axis"])
    half = max(collider["height"] / 2 - collider["radius"], 0.0) if collider["capsule"] else 0.0
    return centre - axis * half, centre + axis * half


def _distance(point: np.ndarray, collider: dict) -> float:
    """From a point to a collider's surface; negative inside."""
    start, end = _ends(collider)
    line = end - start
    along = float(np.clip((point - start) @ line / max(line @ line, 1e-18), 0.0, 1.0))
    return float(np.linalg.norm(point - start - along * line)) - collider["radius"]


def _gap(collider: dict, points, swings: bool = True) -> float:
    """How far the nearest of some points is from touching a collider: its distance from the collider's
    surface in the rest pose, negative inside. An arm collider swings with the arm, so for it this is the
    distance from the ball around the shoulder that holds the collider whichever way the arm is turned.
    swings=False: the points are on the arm themselves and move with the collider."""
    if "pivot" not in collider or not swings:
        return min(_distance(point, collider) for point in points)
    pivot = np.array(collider["pivot"])
    farthest = max(float(np.linalg.norm(end - pivot)) for end in _ends(collider)) + collider["radius"]
    return min(float(np.linalg.norm(point - pivot)) for point in points) - farthest


def _same(one: dict, other: dict) -> bool:
    """Two colliders on one avatar bone that are nearly the same ball or capsule (the game often has two)."""
    if one["avatar_parent"] != other["avatar_parent"] or abs(one["radius"] - other["radius"]) > SAME_COLLIDER:
        return False
    a, b = _ends(one), _ends(other)
    straight = max(float(np.linalg.norm(a[0] - b[0])), float(np.linalg.norm(a[-1] - b[-1])))
    crossed = max(float(np.linalg.norm(a[0] - b[-1])), float(np.linalg.norm(a[-1] - b[0])))
    return min(straight, crossed) <= SAME_COLLIDER


def _inside(inner: dict, outer: dict) -> bool:
    """Is one collider wholly inside another on the same avatar bone? Then it can never be touched."""
    return inner["avatar_parent"] == outer["avatar_parent"] and all(
        _distance(end, outer) + inner["radius"] <= 0 for end in _ends(inner))


def colliders(fitted: FittedOutfit, notes: list[str] | None = None) -> dict[str, dict]:
    """The game's body colliders, moved to the avatar. Positions and axes are in Unity root space.
    notes: gets a line for every collider that was left out."""
    fitter, outfit = fitted.fitter, fitted.outfit
    out: dict[str, dict] = {}
    axis_of = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}
    for name, collider in outfit.colliders.items():
        bone = outfit.bones.get(collider["bone"])
        if bone is None or collider.get("radius", 0) <= 0 or collider.get("bound", "outside") != "outside":
            continue
        matrix = bone.matrix
        scale = float(np.cbrt(abs(np.linalg.det(matrix[:3, :3]))))
        x, y, z, w = collider.get("rotation", [0, 0, 0, 1])
        turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        centre = matrix[:3, :3] @ np.array(collider["center"]) + matrix[:3, 3]
        axis = matrix[:3, :3] @ turn @ axis_of.get(collider.get("direction", "y"), axis_of["y"])
        axis /= max(np.linalg.norm(axis), 1e-9)
        radius = collider["radius"] * scale
        half = max(collider.get("height", 0) * scale / 2 - radius, 0.0)
        points = np.stack([centre, centre - axis * half, centre + axis * half, centre + axis * 0.01])
        moved, maps = fitter.warp(points, linear=True)
        new_axis = moved[2] - moved[1] if half > 1e-4 else moved[3] - moved[0]
        length = np.linalg.norm(new_axis)
        new_axis = new_axis / max(length, 1e-9)
        stretch = np.linalg.norm(maps[0] @ axis)
        across = float(np.sqrt(max(abs(np.linalg.det(maps[0])) / max(stretch, 1e-6), 1e-6)))
        new_radius = radius * across
        new_half = length / 2 if half > 1e-4 else 0.0
        if new_radius > MAX_COLLIDER_RADIUS:
            if notes is not None:
                notes.append(f"Collider {name} left out: a ball of {new_radius:.0f} m is the game's floor, not a body part.")
            continue
        segment = SEGMENTS[fitter.kk_bone_segment.get(collider["bone"], 0)]
        # As VRChat's conversion: a capsule whenever it is longer than a ball (height > 2 * radius).
        capsule = bool(new_half > 0.002)
        # The avatar's limb may be thinner than the fit made the collider: a chain beside it would be held off.
        # The collider keeps its length and gets the limb's thickness.
        thick = _limb_thickness(fitter, segment, moved[0], new_axis, new_half + new_radius, capsule)
        capped = min(new_radius, thick + LIMB_SLACK) if thick is not None else new_radius
        out[name] = {
            "name": name, "segment": _plain(segment),
            "avatar_parent": fitter.profile.nodes[fitter._avatar_node_for(outfit, collider["bone"])]["path"],
            "position": [-float(moved[0][0]), float(moved[0][1]), float(moved[0][2])],
            "axis": [-float(new_axis[0]), float(new_axis[1]), float(new_axis[2])],
            "radius": round(float(capped), 5), "radius_fitted": round(float(new_radius), 5),
            "height": round(float(2 * (new_half + new_radius) if capsule else 2 * capped), 5),
            "capsule": capsule,
            # Chains lie on these: only a bone's end collides, as in the game (VRChat's own DynamicBone
            # conversion sets the same). With whole bones, a chain that grows out of a collider never rests.
            "bones_as_spheres": True,
        }
        side = _arm_side(segment)
        if side and f"{side}_upper_arm" in fitter.av:
            # The shoulder joint this collider swings around (see _gap).
            pivot = fitter.av[f"{side}_upper_arm"]
            out[name]["pivot"] = [-float(pivot[0]), float(pivot[1]), float(pivot[2])]
    return out


def _spread(setting: dict, key: str, values: list, digits: int) -> None:
    """Write a value that changes along a chain: the largest as the plain value (what the component's field
    holds; a curve scales it down from there) and the list per depth. One plain value when they are all equal."""
    values = [round(float(value), digits) for value in values]
    setting[key] = max(values)
    if min(values) != max(values):
        setting[BY_DEPTH[key]] = values
    else:
        setting.pop(BY_DEPTH[key], None)


def _per_depth(setting: dict, key: str, count: int) -> list[float]:
    """A value at every depth: from the list if the setting has one (its last entry stands for deeper ones)."""
    listed = setting.get(BY_DEPTH[key])
    return [float(listed[min(d, len(listed) - 1)]) if listed else float(setting[key]) for d in range(count)]


def _rest_clear(setting: dict, joints: list[tuple[int, np.ndarray]], all_colliders: dict[str, dict], count: int) -> int:
    """Cut the collision radius where a joint rests inside one of the chain's colliders, so that nothing is
    pushed in the rest pose. joints: (depth, place in Unity root space) of every joint the solver moves;
    count: how many depths the chain has. Returns how many joints got a smaller radius.

    The solver pushes the end of a bone out of a collider by radius + collider radius - distance, and does
    not look at an end without a radius (PhysBoneManager.SolveCollisions). Arm colliders are not counted:
    the rest pose has the arms straight out, and in use they hang down."""
    # ... unless the chain hangs on a limb itself: then it moves with the arm collider and never leaves it.
    on_limb = setting.get("where") == "limb"
    solid = [all_colliders[name] for name in setting["colliders"] if on_limb or "pivot" not in all_colliders[name]]
    radius = _per_depth(setting, "radius", count)
    free: dict[int, float] = {}  # depth -> how far its nearest joint is from a collider's surface
    for depth, place in joints:
        free[depth] = min([free.get(depth, np.inf)] + [_distance(place, collider) for collider in solid])
    cut = 0
    for depth, room in free.items():
        if radius[depth] > 0 and (room <= REST_INSIDE or radius[depth] - room > REST_DEEPEST):
            radius[depth] = room - REST_CLEAR if room > REST_INSIDE else 0.0
            cut += sum(1 for other, _ in joints if other == depth)
    if cut:
        _spread(setting, "radius", radius, 5)
    return cut


def physbones(fitted: FittedOutfit, all_colliders: dict[str, dict], overrides: dict | None = None,
              notes: list[str] | None = None) -> list[dict]:
    """One sway setting per chain, as VRChat PhysBone values, made from the game's DynamicBone values the way
    VRChat's own conversion makes them (PhysBoneMigration in the SDK): version 1.0, advanced integration,
    pull = elasticity, spring = 1 - damping, immobile = inert against the world, stiffness as an angle limit,
    the game's force as gravity. notes: gets a line for every chain that was left out."""
    fitter, outfit = fitted.fitter, fitted.outfit
    overrides = overrides or {}
    kept = {bone.source: bone for bone in fitted.bones}
    children: dict[str, list] = {}
    for bone in fitted.bones:
        if bone.parent is not None:
            children.setdefault(bone.parent, []).append(bone)
    roots = {"KK_" + chain["root"] for chain in fitted.chains if chain["root"] in kept}
    out = []
    met: list[list[str]] = []  # per setting: the other chains its bones run into
    for chain in fitted.chains:
        root = chain["root"]
        if root not in kept:
            continue
        ignore = ["KK_" + e for e in chain.get("exclusions", []) if e in kept]
        # The transforms the PhysBone takes: the root and all below it, down to bones it is told to ignore and
        # to the roots of other chains (VRCPhysBoneBase.InitTransforms). depth is what it calls boneChainIndex.
        tree, depth, others = [kept[root]], {kept[root].name: 0}, []
        for bone in tree:
            for child in children.get(bone.name, []):
                if child.name in roots and child.name not in ignore:
                    others.append(child.name)
                elif child.name not in ignore:
                    depth[child.name] = depth[bone.name] + 1
                    tree.append(child)
        last = max(depth.values())
        place = {bone.name: bone.matrix[:3, 3] * [-1.0, 1.0, 1.0] for bone in tree}  # Unity root space, like the colliders
        along, kids = {tree[0].name: 0.0}, {bone.name: 0 for bone in tree}
        for bone in tree[1:]:
            kids[bone.parent] += 1
            along[bone.name] = along[bone.parent] + float(np.linalg.norm(place[bone.name] - place[bone.parent]))
        # What the solver moves is the END of a bone: the joint where its child sits. A bone with several
        # children is left alone (multi child type "ignore"), and so is one without a child or without length.
        moved = [bone for bone in tree[1:] if kids[bone.parent] == 1 and along[bone.name] - along[bone.parent] > 1e-5]
        by_depth: dict[int, list[dict]] = {}
        for particle in chain["particles"]:
            if "KK_" + particle["bone"] in depth:
                by_depth.setdefault(depth["KK_" + particle["bone"]], []).append(particle)
        if not by_depth:
            continue
        if not moved:
            if notes is not None:
                notes.append(f"Sway chain {root} left out: it has no bone with a child to move.")
            continue

        def game(key, d):
            """The game's value for the joints at one depth (at the nearest depth that has particles)."""
            nearest = min(by_depth, key=lambda have: (abs(have - d), have))
            return statistics.median(p[key] for p in by_depth[nearest])

        bone = outfit.bones[root]
        attach = SEGMENTS[fitter.avatar_node_segment[kept[root].avatar_parent]]
        if bone.group == "skirt" or any(outfit.bones[a].group == "skirt" for a in outfit.ancestors(root) if a in outfit.bones):
            where = "skirt"
        elif _plain(attach) == "head":
            where = "head"
        elif _plain(attach) in ("torso", "neck"):
            where = "torso"
        else:
            where = "limb"
        position = bone.matrix[:3, 3]
        _, maps = fitter.warp(position[None], linear=True)
        scale = float(np.cbrt(abs(np.linalg.det(maps[0]))))

        # A DynamicBone particle is a joint. A PhysBone bone is the stretch from a transform to its child, and
        # the solver moves and collides the bone's end. So the bone that starts at depth d takes the values of
        # the particle at depth d + 1: the lists by bone have `last` entries, and the component reads entry d
        # at the time d / (last - 1) (CalcBoneRatio). A radius belongs to a joint: `last + 1` entries, read at
        # d / last (CalcTransformRatio); the end of the bone at depth d collides with entry d + 1.
        ends = range(1, last + 1)
        weight = float(chain.get("weight", 1.0))
        limit = []
        for d in ends:
            # The game keeps a particle within restLength * (1 - stiffness) * 2 of its rest place: the chord of
            # the angle 2 * asin(1 - stiffness), which is also the SDK's StiffToMaxAngle table. The chain's
            # weight blends the stiffness towards 1 first (a weight of 0 is a rigid chain).
            stiffness = 1.0 + (game("stiffness", d) - 1.0) * weight
            angle = float(np.degrees(2 * np.arcsin(np.clip(1.0 - stiffness, 0.0, 1.0))))
            limit.append(min(angle, SKIRT_LIMIT) if where == "skirt" else angle)
        if max(limit[depth[joint.name] - 1] for joint in moved) < 0.5:
            if notes is not None:
                notes.append(f"Sway chain {root} left out: the game holds every bone of it stiff.")
            continue
        # The game moves every particle down by its force on each step; a PhysBone's gravity is a share of the
        # bone's length. The game's "gravity" fades in the rest pose (falloff 1), its "force" does not.
        pulls, pushes = chain.get("gravity", [0, 0, 0])[1], chain.get("force", [0, 0, 0])[1]
        down, falloff = (pulls, 1.0) if abs(pulls) > abs(pushes) else (pushes, 0.0)
        average = float(np.mean([along[joint.name] - along[joint.parent] for joint in tree[1:]]))
        gravity = float(np.clip(-down * scale / max(average, 1e-5), 0.0, 1.0))

        # Colliders: what the chain can reach from its root with its whole length, less those that lie inside
        # another one. Of these, the ones the chain hangs nearest to: every one costs the same on every frame.
        start, length = place[tree[0].name], max(along.values())
        reach = [name for name in dict.fromkeys(chain.get("colliders", []))
                 if name in all_colliders and all_colliders[name]["segment"] in COLLIDE_WITH[where]
                 and _gap(all_colliders[name], [start], where != "limb") <= length + REACH_MARGIN]
        reach = [name for name in reach
                 if not any(other != name and _inside(all_colliders[name], all_colliders[other]) for other in reach)]
        # Of two that are nearly the same, the bigger one (the first by name if they are equal) stands for both.
        reach = [name for name in reach
                 if not any(other != name and _same(all_colliders[name], all_colliders[other])
                            and (all_colliders[other]["radius"], other) > (all_colliders[name]["radius"], name) for other in reach)]
        ranked = sorted(reach, key=lambda name: _gap(all_colliders[name], list(place.values()), where != "limb"))
        names = ranked[:MAX_COLLIDERS]

        setting = {"root": "KK_" + root, "where": where, "version": "1.0", "integration": "advanced"}
        _spread(setting, "pull", [np.clip(game("elasticity", d), 0.0, 1.0) for d in ends], 4)
        _spread(setting, "spring", [np.clip(1.0 - game("damping", d), 0.0, 1.0) for d in ends], 4)
        setting.update({"stiffness": 0.0, "gravity": round(gravity, 4), "gravity_falloff": falloff, "immobile_type": "world"})
        _spread(setting, "immobile", [np.clip(game("inert", d), 0.0, 1.0) for d in ends], 4)
        # A joint without a radius would collide with nothing; in the game it is still kept out as a point.
        point = POINT_RADIUS if names else 0.0
        _spread(setting, "radius", [max(game("radius", d) * scale, point) for d in range(last + 1)], 5)
        if min(limit) >= NO_LIMIT:
            setting["limit_angle"] = 0.0
        else:
            _spread(setting, "limit_angle", [180.0 if angle >= NO_LIMIT else angle for angle in limit], 1)
        setting.update({"colliders": names, "collider_gaps": [], "ignore": ignore, "bones": len(tree)})
        if ranked[MAX_COLLIDERS:]:
            setting["colliders_left_out"] = ranked[MAX_COLLIDERS:]   # further away than the eight kept
        for override in (overrides.get(where, {}), overrides.get(root, {}), overrides.get("KK_" + root, {})):
            override = dict(override)
            if override.pop("collision", True) is False:
                override["colliders"] = []   # "collision": false switches the chain's collision off
            setting.update(override)
            # A plain value from the user stands for the whole chain.
            for key, listed in BY_DEPTH.items():
                if key in override and listed not in override:
                    setting.pop(listed, None)
        setting["colliders"] = [name for name in setting["colliders"] if name in all_colliders]
        joints = [(depth[joint.name], place[joint.name]) for joint in moved]
        setting["joints_cleared"] = _rest_clear(setting, joints, all_colliders, last + 1)
        radius = _per_depth(setting, "radius", last + 1)
        if not any(radius[d] > 0 for d, _ in joints):
            setting["colliders"] = []  # no joint of this chain has a radius: it collides with nothing
        setting["collider_gaps"] = [round(_gap(all_colliders[name], list(place.values()), where != "limb"), 4)
                                    for name in setting["colliders"]]
        out.append(setting)
        met.append(others)
    # A chain stops where another one starts. The component only stops at chains it can see, so it has to be
    # told of the ones that were left out.
    made = {setting["root"] for setting in out}
    for setting, others in zip(out, met):
        setting["ignore"] = setting["ignore"] + [name for name in others if name not in made]
    return out


def groups(fitted: FittedOutfit) -> list[dict]:
    """Menu toggles: which meshes switch together, and what of the avatar's own they replace."""
    fitter = fitted.fitter
    config = fitter.profile.config
    result: dict[str, dict] = {}

    def add(key, label, mesh, hide=()):
        group = result.setdefault(key, {"key": key, "label": label, "meshes": [], "hide_avatar": []})
        group["meshes"].append(mesh.name)
        for path in hide:
            if path not in group["hide_avatar"]:
                group["hide_avatar"].append(path)

    for mesh in fitted.meshes:
        lowered = mesh.name.lower()
        if mesh.kind == "hair" and not re.search(HEAD_ACCESSORY_WORDS, lowered):
            add("hair", "헤어", mesh, config.get("hide_with_hair", []))
        elif mesh.kind == "clothes":
            label = next((text for pattern, text in CLOTHES_NAMES if re.search(pattern, lowered)), None)
            stem = _clean(mesh.name)
            if label is None:
                label = stem
            add("clothes:" + stem, label, mesh)
        elif re.search(TAIL_WORDS, lowered):
            add("tail", "꼬리", mesh, config.get("hide_with_tail", []))
        elif mesh.attach.startswith("a_n_head") or mesh.attach.startswith("a_n_hair") or mesh.kind == "hair":
            add("head", "머리 장식", mesh, config.get("hide_with_head_accessories", []))
        else:
            region = {"a_n_neck": ("neck", "목 장식"), "a_n_bust": ("bust", "가슴 장식"), "a_n_nip": ("bust", "가슴 장식"),
                      "a_n_back": ("back", "등 장식"), "a_n_waist": ("waist", "허리 장식"), "a_n_kokan": ("waist", "허리 장식"),
                      "a_n_ana": ("waist", "허리 장식"),
                      "a_n_shoulder": ("arm", "팔 장식"), "a_n_arm": ("arm", "팔 장식"), "a_n_elbo": ("arm", "팔 장식"),
                      "a_n_wrist": ("hand", "손목 장식"), "a_n_hand": ("hand", "손목 장식"), "a_n_ind": ("hand", "손목 장식"),
                      "a_n_mid": ("hand", "손목 장식"), "a_n_ring": ("hand", "손목 장식"),
                      "a_n_leg": ("leg", "다리 장식"), "a_n_knee": ("leg", "다리 장식"), "a_n_ankle": ("leg", "다리 장식"),
                      "a_n_heel": ("leg", "다리 장식")}
            key, label = next((value for prefix, value in region.items() if mesh.attach.startswith(prefix)), ("other", "기타 장식"))
            add("accessory:" + key, label, mesh)
    # Labels must be unique inside one menu.
    seen: dict[str, int] = {}
    for group in result.values():
        count = seen.get(group["label"], 0) + 1
        seen[group["label"]] = count
        if count > 1:
            group["label"] = f"{group['label']} {count}"
    order = {"clothes": 0, "hair": 1, "head": 2, "tail": 3, "accessory": 4}
    return sorted(result.values(), key=lambda g: order.get(g["key"].split(":")[0], 9))
