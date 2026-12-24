"""Which shape of the avatar's foot suits an outfit's shoes, and where the floor is under them.

Avatar bodies made for dress-up have blend shapes that turn the foot at the ankle: flat for sneakers,
raised for heels. Bones do not move with a blend shape, only the skin does. The rule here:

  * an outfit without shoes leaves the avatar's foot alone;
  * shoes are fitted to the flat foot, unless the game's shoes were made for a raised heel (the game's
    foot is tilted, or the shoe has a heel block that tilts it): then to the avatar's foot state whose
    sole slopes most like that;
  * the footwear pieces switch that state on while they are worn (a Modular Avatar Shape Changer).

The profile's config.json names the states:
    "foot_states": {"mesh": "Body all", "states": {"flat": {"High heels_OFF": 100}, "low": {}, "high": {"High heels_ON": 100}}}
"flat" is the state without a raised heel; an empty state is the avatar's foot as it is.
"""
from __future__ import annotations

import numpy as np

from .fit import Fitter

LABELS = {"flat": "평발", "low": "낮은 굽", "high": "하이힐", "keep": "그대로"}


def _sole(vertices: np.ndarray, ankle: np.ndarray, toes: np.ndarray):
    """(underside of the heel, underside of the toe tips, sole angle in degrees) of the foot at this ankle."""
    mask = (np.abs(vertices[:, 0] - ankle[0]) < 0.06) & (vertices[:, 1] < ankle[1] + 0.03) & (vertices[:, 2] > ankle[2] - 0.08)
    marks = Fitter._foot_marks(vertices, mask, {"left_ankle": ankle, "left_toes": toes}, "left")
    if marks is None:
        return None
    heel, tip = marks
    return heel, tip, float(np.degrees(np.arctan2(heel[1] - tip[1], max(tip[2] - heel[2], 1e-6))))


def states(fitter: Fitter) -> dict[str, dict]:
    """{state: {"shapes": {shape: weight}, "angle": sole angle, "lowest": lowest point of the foot}} for the
    avatar; empty if the profile names no foot states."""
    profile = fitter.profile
    config = profile.config.get("foot_states")
    toe_name = profile.config.get("extra_joints", {}).get("left_toes")
    if not config or "left_foot" not in profile.humanoid or toe_name not in profile.node_by_name:
        return {}
    ankle, toes = profile.position(profile.humanoid["left_foot"]), profile.position(profile.node_by_name[toe_name])
    mesh = profile.mesh(config["mesh"])
    base = mesh.positions - mesh.shift if mesh.shift is not None else mesh.positions
    rotation = profile.nodes[profile.mesh_node(config["mesh"])]["world"][:3, :3]
    index_of = {shape["name"]: i for i, shape in enumerate(mesh.shapes)}
    found = {}
    for name, shapes in config["states"].items():
        if any(shape not in index_of for shape in shapes):
            continue
        positions = base
        for shape, weight in shapes.items():
            positions = positions + mesh.shape_delta_root(index_of[shape], rotation) * (weight / 100.0)
        sole = _sole(positions, ankle, toes)
        if sole:
            foot = positions[(np.abs(positions[:, 0] - ankle[0]) < 0.06) & (positions[:, 1] < ankle[1])]
            found[name] = {"shapes": dict(shapes), "angle": round(sole[2], 1), "lowest": float(foot[:, 1].min())}
    return found


def game_shoes(fitter: Fitter, index: int) -> dict | None:
    """What the game's shoes of outfit `index` were made for: {"mesh", "foot_angle", "heel_mm", "ball_mm",
    "pitch", "angle"}; None if the outfit puts no sole under the foot."""
    bundle, kk = fitter.bundle, fitter.kk
    if "left_ankle" not in kk or "left_toes" not in kk:
        return None
    ankle, toes = kk["left_ankle"], kk["left_toes"]
    sole = _sole(fitter.kk_positions, ankle, toes)
    if sole is None:
        return None
    heel, tip, foot_angle = sole
    best = None
    for mesh in bundle.outfit(index).meshes:
        if mesh.joints is None or len(mesh.positions) < 100:
            continue
        points = mesh.positions[np.abs(mesh.positions[:, 0] - ankle[0]) < 0.08]
        back = points[(np.abs(points[:, 2] - heel[2]) < 0.025) & (points[:, 1] < heel[1] + 0.01)]
        front = points[(np.abs(points[:, 2] - (tip[2] - 0.02)) < 0.025) & (points[:, 1] < tip[1] + 0.01)]
        if len(back) < 5 or len(front) < 5:
            continue
        under_heel, under_ball = heel[1] - back[:, 1].min(), tip[1] - front[:, 1].min()
        if max(under_heel, under_ball) < 0.004:
            continue  # a sock: nothing under the foot
        if best is None or under_heel > best["heel_mm"] / 1000:
            pitch = float(np.degrees(np.arctan2(under_heel - under_ball, max(tip[2] - heel[2], 1e-6))))
            best = {"mesh": mesh.name, "foot_angle": round(foot_angle, 1), "heel_mm": round(under_heel * 1000, 1),
                    "ball_mm": round(under_ball * 1000, 1), "pitch": round(pitch, 1), "angle": round(foot_angle + pitch, 1)}
    return best


def choose(fitter: Fitter, index: int, wanted: str = "auto") -> dict:
    """The foot state for outfit `index`.

    wanted: "auto", "keep" (never touch the avatar's foot) or the name of a state.
    Returns {"state": name or None, "shapes": {mesh: {shape: weight}}, "states": {...}, "shoes": {...} or None,
    "raised": bool, "note": text for the log}. state None: the avatar's foot is left as it is."""
    available = states(fitter)
    shoes = game_shoes(fitter, index)
    choice = {"state": None, "shapes": {}, "states": available, "shoes": shoes, "raised": False, "wanted": wanted, "note": ""}
    if not available:
        return choice
    mesh = fitter.profile.config["foot_states"]["mesh"]
    if wanted == "keep":
        choice["note"] = "foot left as it is (heel: keep)"
        return choice
    if wanted in available:
        state = wanted
        choice["note"] = f"foot state '{state}' as asked"
    elif shoes is None:
        choice["note"] = "no shoes: foot left as it is"
        return choice
    else:
        state = min(available, key=lambda name: (abs(available[name]["angle"] - shoes["angle"]), name != "flat"))
        choice["note"] = (f"{shoes['mesh']}: foot {shoes['foot_angle']:.0f}°, heel block {shoes['heel_mm'] - shoes['ball_mm']:.0f} mm "
                          f"-> made for a sole at {shoes['angle']:.0f}°; avatar " +
                          ", ".join(f"{name} {entry['angle']:.0f}°" for name, entry in available.items()) + f" -> {state}")
    flat = min(available, key=lambda name: abs(available[name]["angle"]))
    choice.update(state=state, raised=state != flat)
    if available[state]["shapes"]:
        choice["shapes"] = {mesh: {shape: float(weight) for shape, weight in available[state]["shapes"].items()}}
    return choice


def mark(fitted, groups: list[dict], choice: dict) -> None:
    """Every menu group with a piece on the feet switches the foot state on while it is worn."""
    if not choice.get("shapes"):
        return
    profile = fitted.fitter.profile
    ankles = [profile.joint(f"{side}_foot") for side in ("left", "right")]
    height = max(a[1] for a in ankles if a is not None)
    on_feet = {m.name for m in fitted.meshes if m.kind == "clothes" and int((m.positions[:, 1] < height).sum()) >= 30}
    # Every shape of every state is written, so that two states never add up.
    every = {shape for entry in choice["states"].values() for shape in entry["shapes"]}
    entries = []
    for mesh, values in choice["shapes"].items():
        path = profile.nodes[profile.mesh_node(mesh)]["path"]
        entries += [{"mesh": path, "shape": shape, "value": float(values.get(shape, 0.0))} for shape in sorted(every)]
    for group in groups:
        if on_feet.intersection(group["meshes"]):
            group["set_shapes"] = [dict(entry) for entry in entries]


def floor(fitted, choice: dict) -> dict | None:
    """Where the ground is under this outfit's shoes: {"y": metres above the avatar's floor (negative: below),
    "mesh": the shoe}; None without shoes."""
    if not choice.get("shoes"):
        return None
    shoe = next((m for m in fitted.meshes if m.name == choice["shoes"]["mesh"]), None)
    if shoe is None:
        return None
    return {"y": round(float(shoe.positions[:, 1].min()), 4), "mesh": shoe.name}
