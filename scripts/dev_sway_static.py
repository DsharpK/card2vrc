"""Developer check: what the sway chains of a recipe do at rest, worked out without Unity.

    python scripts/dev_sway_static.py <recipe folder> [part of a chain's name ...]

Per chain: where it hangs, its bones and length, the values per depth as the PhysBone component will read
them, the colliders with the gap that ranked them (from the chain's nearest joint centre to the collider's
surface; for an arm collider, to the ball around the shoulder it swings in), and how deep the joints rest in
each collider by the solver's own rule (PhysBoneManager.SolveCollisions). A joint that rests in a collider is
pushed out on every step, so the chain never hangs the way it was fitted. Arm colliders are listed but not
counted: the rest pose has the arms straight out, in use they hang down.

Exit code 1 if a joint rests more than 3 mm deep in a collider that counts.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
DEEPEST = 0.003
BY_DEPTH = {"pull": "pull_by_depth", "spring": "spring_by_depth", "immobile": "immobile_by_depth",
            "radius": "radius_by_depth", "limit_angle": "limit_by_depth"}


def local(entry) -> np.ndarray:
    x, y, z, w = entry["rotation"]
    turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    matrix = np.eye(4)
    matrix[:3, :3] = turn * np.array(entry["scale"])[None, :]
    matrix[:3, 3] = entry["position"]
    return matrix


def rest_pose(recipe) -> dict[str, np.ndarray]:
    """World matrix of every bone the way the builder stacks them: avatar bones by path, outfit bones by name."""
    entries = {bone["path"]: (bone, bone["parent"]) for bone in recipe["avatar_bones"]}
    entries.update({bone["name"]: (bone, bone["parent"] or bone["avatar_parent"]) for bone in recipe["bones"]})
    world: dict[str, np.ndarray] = {}

    def solve(key):
        if key not in world:
            entry, parent = entries[key]
            world[key] = solve(parent) @ local(entry) if parent is not None else local(entry)
        return world[key]

    for key in entries:
        solve(key)
    return world


def at(entry, key, index):
    """A value of one depth the way the builder fills the curve: the list's last entry stands for deeper ones."""
    listed = entry.get(BY_DEPTH[key])
    return listed[min(index, len(listed) - 1)] if listed else entry[key]


def depth_in_collider(begin, end, radius_begin, radius_end, collider, scale):
    """How deep the solver finds the end of a bone in a collider; None when it does not look at all."""
    if radius_end <= 0:
        return None
    radius = collider["radius"] * scale
    centre, axis = np.array(collider["position"]), np.array(collider["axis"])
    half = max(collider["height"] * scale / 2 - radius, 0.0) if collider["capsule"] else 0.0
    near = centre + axis * float(np.clip((end - centre) @ axis, -half, half))
    point, size = end, radius_end
    if radius_begin > 0 and not collider.get("bones_as_spheres", False):
        # The whole bone collides: the nearest point of it, though not nearer to its start than the start's radius.
        along = end - begin
        length = float(np.linalg.norm(along))
        ratio = float(np.clip((near - begin) @ along / max(length * length, 1e-18), 0.0, 1.0))
        ratio = max(ratio, 1 - max(0.0, (length - radius_begin) / length))
        point, size = begin + along * ratio, radius_begin + (radius_end - radius_begin) * ratio
    return size + radius - float(np.linalg.norm(point - near))


def chain_tree(recipe, entry):
    """[(bone name, depth, parent)] the PhysBone will move: VRCPhysBoneBase.InitTransforms."""
    children: dict[str, list[str]] = {}
    for bone in recipe["bones"]:
        children.setdefault(bone["parent"], []).append(bone["name"])
    stop = set(entry["ignore"]) | {other["root"] for other in recipe["physbones"]}
    tree = [(entry["root"], 0, None)]
    for name, depth, _ in tree:
        tree += [(child, depth + 1, name) for child in children.get(name, []) if child not in stop]
    return tree


def report(recipe, entry, world, colliders, scale_of):
    tree = chain_tree(recipe, entry)
    place = {name: world[name][:3, 3] for name, _, _ in tree}
    count: dict[str, int] = {}
    reach = {entry["root"]: 0.0}
    for name, _, parent in tree[1:]:
        count[parent] = count.get(parent, 0) + 1
        reach[name] = reach[parent] + float(np.linalg.norm(place[name] - place[parent]))
    last = max(depth for _, depth, _ in tree)
    # With "ignore" for bones with several children, a bone moves only if it has exactly one child: its end.
    ends = [(name, depth, parent) for name, depth, parent in tree[1:] if count[parent] == 1
            and np.linalg.norm(place[name] - place[parent]) > 8e-6]
    kind = f"{entry.get('version', '1.1')} {entry.get('integration', 'simplified')}, immobile {entry.get('immobile_type', 'all')}"
    print(f"{entry['root']}  [{entry['where']}]  {len(tree)} bones, deepest {last}, {len(ends)} move, length {max(reach.values()) * 1000:.0f} mm")
    print(f"    {kind}, gravity {entry['gravity']:g} (falloff {entry['gravity_falloff']:g})"
          + (f", stiffness {entry['stiffness']:g}" if "stiffness" in entry else "")
          + (f", {entry['joints_cleared']} joints given a smaller radius" if entry.get("joints_cleared") else ""))
    if last == 0:
        print("    cannot move: no bone under the root")
        return None
    # A bone's values are those of the bone that starts at that depth (it moves the joint one deeper); a radius
    # is that of the joint at that depth.
    print("    bone at depth " + "".join(f"{d:>8d}" for d in range(last)))
    for key, label, form in (("pull", "pull", "{:8.3f}"), ("spring", "spring", "{:8.3f}"), ("immobile", "immobile", "{:8.3f}"),
                             ("limit_angle", "limit deg", "{:8.1f}")):
        values = [at(entry, key, d) for d in range(last)]
        if key == "limit_angle":  # 0 as the one value of a chain, and 179 or more anywhere, mean no limit
            values = [v if v < 179 and (v > 0 or BY_DEPTH[key] in entry) else None for v in values]
        print(f"    {label:<14s}" + "".join("       -" if v is None else form.format(v) for v in values))
    print("    joint at depth" + "".join(f"{d:>8d}" for d in range(last + 1)))
    print("    radius mm     " + "".join(f"{at(entry, 'radius', d) * 1000:8.1f}" for d in range(last + 1)))

    worst = None
    chosen = [name for name in entry["colliders"] if name in colliders]
    gaps = entry.get("collider_gaps") or [None] * len(chosen)
    if not chosen:
        print("    colliders: none")
    for name, gap in zip(chosen, gaps):
        collider = colliders[name]
        deepest = None
        for joint, depth, parent in ends:
            found = depth_in_collider(place[parent], place[joint], at(entry, "radius", depth - 1), at(entry, "radius", depth),
                                      collider, scale_of[name])
            if found is not None and (deepest is None or found > deepest[0]):
                deepest = (found, joint)
        arm = "pivot" in collider
        text = "no joint collides" if deepest is None else f"deepest {deepest[0] * 1000:+.1f} mm at {deepest[1]}"
        print(f"    {name:<34s} {'gap ' + format(gap * 1000, '+.0f') + ' mm' if gap is not None else '':<14s} "
              f"r {collider['radius'] * 1000:.1f}  {text}{'  (arm: not counted)' if arm else ''}"
              f"{'' if collider.get('bones_as_spheres') else '  (whole bone collides)'}")
        if deepest is not None and not arm and (worst is None or deepest[0] > worst[0]):
            worst = (deepest[0], deepest[1], name)
    if worst is not None:
        print(f"    rest: deepest {worst[0] * 1000:+.1f} mm ({worst[1]} in {worst[2]})" + ("   <-- TOO DEEP" if worst[0] > DEEPEST else ""))
    return worst


def main():
    folder = Path(sys.argv[1])
    wanted = sys.argv[2:]
    recipe = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
    world = rest_pose(recipe)
    colliders = {c["name"]: c for c in recipe["colliders"]}
    # A collider grows with the largest scale of the bone it sits on (CollisionScene.ShapeData.UpdateShape).
    scale_of = {name: float(np.linalg.norm(world[c["avatar_parent"]][:3, :3], axis=0).max()) for name, c in colliders.items()}
    print(f"{folder}: {len(recipe['physbones'])} chains, {len(colliders)} colliders")
    for name, c in colliders.items():
        before = c.get("radius_fitted")
        print(f"  {name:<34s} {c['segment']:<10s} {'capsule' if c['capsule'] else 'sphere ':<8s} "
              f"r {'' if before is None else format(before * 1000, '.1f') + ' -> '}{c['radius'] * 1000:.1f} mm"
              f"{'' if not c['capsule'] else '  h ' + format(c['height'] * 1000, '.0f')}"
              f"{'' if abs(scale_of[name] - 1) < 1e-4 else '  x' + format(scale_of[name], '.3f') + ' (scaled bone)'}"
              f"{'  bones as spheres' if c.get('bones_as_spheres') else ''}{'  arm' if 'pivot' in c else ''}")
    for note in recipe.get("sway_notes", []):
        print("  note: " + note)
    print()
    bad, checked = [], 0
    for entry in recipe["physbones"]:
        if wanted and not any(part in entry["root"] for part in wanted):
            continue
        if entry["root"] not in world:
            continue
        worst = report(recipe, entry, world, colliders, scale_of)
        checked += 1
        if worst is not None and worst[0] > DEEPEST:
            bad.append((entry["root"],) + worst)
        print()
    print(f"{checked} chains checked; {len(bad)} rest more than {DEEPEST * 1000:.0f} mm deep in a collider"
          + "".join(f"\n  {root}: {depth * 1000:+.1f} mm ({joint} in {collider})" for root, depth, joint, collider in bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
