"""Sway check: how a built outfit prefab moves under VRChat's own PhysBone code.

Unity plays the prefab in the builder project (unity_scripts/builder/SwayCheck.cs) through a list of motions and
writes down where every chain bone was on every frame. This module makes the job, runs Unity, and turns the
frames into numbers and findings per chain.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import unity_build
from .profile import Profile

ROOT = Path(__file__).resolve().parent.parent

# Times are frames of 1/60 s, the solver's own step; angles are degrees, lengths metres.
DEFAULTS = {
    "frame_rate": 60,
    # A wait lasts at least its frames and then until every chain is at rest (no tip faster than "quiet" m/s),
    # at most "longest_wait" frames. A fixed wait measures chains that are still on their way.
    "arms_angle": 70, "arms_frames": 20, "settle_frames": 60,
    "walk_distance": 0.6, "walk_frames": 30, "walk_wait": 30,
    "head_angle": 45, "head_frames": 15, "head_wait": 30,
    "bow_angle": 40, "bow_frames": 30, "bow_hold": 30,
    "return_wait": 30,
    "quiet": 0.01, "longest_wait": 900,
    # False: the chains are played without their colliders, to tell what the colliders do from what the chains do.
    "collision": True,
    # True: every prefab is also played a second time without colliders ("<name>_free"), and "pushed" is
    # measured between the two. Without it, "displaced" is measured from the pose the chain was built in.
    "compare": True,
    "size": 900, "colliders": True,
    # False: the pictures are drawn with a plain shader of the check's own instead of the outfit's materials.
    "own_materials": False,
}
VIEWS = [{"name": "front", "yaw": 0}, {"name": "back", "yaw": 180}, {"name": "left", "yaw": 270}]

# When a chain counts as a finding.
DISPLACED_M, DISPLACED_SHARE, DISPLACED_ANGLE = 0.02, 0.15, 25.0
RESTLESS_SPEED = 0.01      # the same as "quiet": a chain above it when the longest wait is over never rests
SLOW_SECONDS = 2.5
# After a step of walk_distance a chain that was left behind by more than this share of the step, and by more
# than this share of its own length, trails like something weightless.
TRAIL_OF_STEP, TRAIL_OF_LENGTH = 0.6, 0.5
TRAIL_SHORT, TRAIL_LEAST = 0.7, 0.03   # a short chain: by this share of its own length, and at least this far
INERT_M = 0.0001
FREE = "_free"


def make_job(settings: dict, prefabs: list[str], out: str | Path, profile_name: str | None = None,
             tune: dict | None = None, **changes) -> dict:
    """The job for SwayCheck.cs: the standard motions, with the avatar's bone paths from its profile.

    prefabs: asset paths inside the builder project. changes: other values for DEFAULTS.
    tune: {asset: {chain root name: {"scale": factor, "collision": False}}}, changes to play the chains with."""
    unknown = set(changes) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Not a setting of the sway check: {sorted(unknown)}")
    n = {**DEFAULTS, **changes}
    profile = Profile(ROOT / "profiles" / (profile_name or settings["default_profile"]))

    def path(human: str) -> str | None:
        node = profile.humanoid.get(human)
        return None if node is None else profile.nodes[node]["path"]

    def turns(parts: list[tuple[str, list[float], float]]) -> list[dict]:
        return [{"path": path(human), "axis": axis, "scale": scale} for human, axis, scale in parts if path(human)]

    # The avatar faces +Z in Unity and its left arm points to -X; turns are about these axes of the built pose.
    bend = [h for h in ("spine", "chest") if path(h)]
    channels = {
        "arms": {"turn": turns([("left_upper_arm", [0, 0, 1], 1.0), ("right_upper_arm", [0, 0, 1], -1.0)])},
        "walk": {"move": [0, 0, 1]},
        "head": {"turn": turns([("head", [0, 1, 0], 1.0)])},
        "bow": {"turn": turns([(h, [1, 0, 0], 1.0 / len(bend)) for h in bend])},
    }
    def wait(name: str, frames: int, **more) -> dict:
        return {"name": name, "frames": frames, "quiet": n["quiet"], "max_frames": max(frames, n["longest_wait"]), **more}

    steps = [
        # Two frames as built, so that the chains are taken into the simulation in the pose they were made in.
        {"name": "rest", "frames": 2},
        {"name": "arms", "frames": n["arms_frames"], "set": {"arms": n["arms_angle"]}},
        wait("settle", n["settle_frames"], shot="settled"),
        {"name": "walk", "frames": n["walk_frames"], "set": {"walk": n["walk_distance"]}, "watch": True},
        wait("walk_wait", n["walk_wait"], watch=True, peak_shot="walk_peak"),
        {"name": "head", "frames": n["head_frames"], "set": {"head": n["head_angle"]}},
        wait("head_wait", n["head_wait"]),
        {"name": "head_back", "frames": n["head_frames"], "set": {"head": 0}},
        wait("head_back_wait", n["return_wait"]),
        {"name": "bow", "frames": n["bow_frames"], "set": {"bow": n["bow_angle"]}},
        wait("bow_hold", n["bow_hold"]),
        {"name": "bow_back", "frames": n["bow_frames"], "set": {"bow": 0}},
        wait("bow_back_wait", n["return_wait"], shot="end"),
    ]
    out = Path(out)
    entries, used = [], set()
    for asset in prefabs:
        name, number = Path(asset).stem, 2
        while name in used:   # two prefabs of the same file name must not share a folder
            name, number = f"{Path(asset).stem}_{number}", number + 1
        used.add(name)
        entries.append({"asset": asset, "name": name, "output": str(out / name), **({"tune": tune[asset]} if tune and tune.get(asset) else {})})
        if n["compare"] and n["collision"]:
            entries.append({"asset": asset, "name": name + FREE, "output": str(out / (name + FREE)), "collision": False,
                            "pictures": False, "twin_of": name})
    return {
        "frame_rate": n["frame_rate"],
        "walk_distance": n["walk_distance"],
        "collision": bool(n["collision"]),
        "prefabs": entries,
        "channels": channels,
        "steps": steps,
        "renders": {"size": n["size"], "views": VIEWS, "first": "rest", "colliders": bool(n["colliders"]),
                    "own_materials": bool(n["own_materials"])},
    }


def run(settings: dict, job: dict, work: str | Path, log: Callable[[str], None] = print, timeout: int = 900) -> dict:
    """Play the job's prefabs in Unity and measure them. Returns the result, also written to work/sway_result.json."""
    project = unity_build.ensure_builder(settings, log)
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    job_path, raw_path, log_path = work / "sway_job.json", work / "sway_unity.json", work / "unity_sway.log"
    job = dict(job, result=str(raw_path), timeout=max(60, timeout - 60),
               prefabs=[dict(p, output=str(Path(p["output"]).resolve())) for p in job["prefabs"]])
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
    raw_path.unlink(missing_ok=True)
    lock = project / "Temp" / "UnityLockfile"
    if lock.exists():
        try:
            lock.unlink()  # left behind by a Unity that was killed; one that still runs holds on to it
        except OSError:
            raise RuntimeError(f"The builder project is open in another Unity ({project}); wait for it to finish.")
    # No -quit: play mode needs the editor to keep running. The script ends Unity itself when it is done.
    command = [settings["unity_editor"], "-batchmode", "-projectPath", str(project),
               "-executeMethod", "KK2VRC.Builder.SwayCheck.Run", "-kk2vrcSway", str(job_path), "-logFile", str(log_path)]
    log("Playing the outfit in Unity to watch it sway.")
    started = time.time()
    process = subprocess.Popen(command)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Unity did not finish the sway check within {timeout} s and was stopped. See {log_path}")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=60)
    if not raw_path.exists():
        tail = ""
        if log_path.exists():
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            broken = list(dict.fromkeys(line for line in lines if "error CS" in line))
            if broken:
                # The check shares its assembly with PackageBuilder.cs: an error in either stops both.
                raise RuntimeError("The builder scripts do not compile, so the sway check could not run:\n"
                                   + "\n".join(broken[:15]))
            errors = [line for line in lines if "KK2VRC" in line or "Exception" in line]
            tail = "\n".join((errors or lines)[-15:])
        raise RuntimeError(f"Unity exited with code {process.returncode} without a sway result.\n{tail}")
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    if raw.get("state") != "succeeded":
        raise RuntimeError("The sway check failed in Unity:\n" + raw.get("error", "unknown error"))
    raw["walk_distance"] = job.get("walk_distance")
    result = measure(raw, job["frame_rate"])
    result["seconds"] = round(time.time() - started, 1)
    result["collision"] = job.get("collision", True)
    result["walk_distance"] = job.get("walk_distance")
    package = project / "Packages" / "com.vrchat.avatars" / "package.json"
    result["sdk"] = json.loads(package.read_text(encoding="utf-8-sig")).get("version") if package.exists() else None
    (work / "sway_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Sway check finished in {result['seconds']:.0f} s.")
    return result


def measure(raw: dict, rate: float = 60.0) -> dict:
    """Add to every chain what it did ("settled", "walk", "head", "bow") and the findings to the result.

    Positions are taken in the frame of the chain root's parent, so "from rigid" means: from where the bone
    would be if the chain did not sway at all."""
    result = dict(raw, frame_rate=rate)
    traces = {}
    for prefab in result["prefabs"]:
        data = np.fromfile(prefab["trace"], dtype=np.float32).astype(np.float64)
        data = data.reshape(prefab["rows"], prefab["columns"], prefab["width"])
        traces[prefab["name"]] = data
        span = {s["name"]: (s["first"], s["last"]) for s in prefab["steps"]}
        capped = {s["name"] for s in prefab["steps"] if s.get("capped")}
        order = [s["name"] for s in prefab["steps"]]
        prefab["waits_cut_short"] = sorted(capped)
        for chain in prefab["chains"]:
            _measure_chain(chain, data[:, chain["offset"]:chain["offset"] + len(chain["bones"])], span, rate, capped)
            if "settled" in chain:
                # A chain below a bone that the pose turned (the arms) is compared with the turned shape.
                chain["settled"]["parent_turn"] = round(chain["parent_turn"][order.index("settle")], 1)
    # What the colliders do: the same chain at rest with and without them.
    by_name = {prefab["name"]: prefab for prefab in result["prefabs"]}
    for free in result["prefabs"]:
        with_colliders = by_name.get(free.get("twin_of") or "")
        if with_colliders is None:
            continue
        with_colliders["compared"] = True
        loose = {chain["name"]: chain for chain in free["chains"]}
        a_rows = {s["name"]: s["last"] for s in with_colliders["steps"]}
        b_rows = {s["name"]: s["last"] for s in free["steps"]}
        for chain in with_colliders["chains"]:
            other = loose.get(chain["name"])
            if other is None or "settled" not in chain or len(other["bones"]) != len(chain["bones"]):
                continue
            a = traces[with_colliders["name"]][a_rows["settle"], chain["offset"]:chain["offset"] + len(chain["bones"])]
            b = traces[free["name"]][b_rows["settle"], other["offset"]:other["offset"] + len(other["bones"])]
            parents = np.array(chain["parents"])
            tips = [i for i in range(len(parents)) if i not in set(parents.tolist())]
            far = max(tips, key=lambda i: float(np.linalg.norm(a[i, :3] - b[i, :3])))
            worst = 0.0
            for i, parent in enumerate(parents):
                if parent < 0:
                    continue
                u, v = a[i, :3] - a[parent, :3], b[i, :3] - b[parent, :3]
                size = np.linalg.norm(u) * np.linalg.norm(v)
                if size > 1e-12:
                    worst = max(worst, float(np.degrees(np.arccos(np.clip(u @ v / size, -1.0, 1.0)))))
            chain["pushed"] = {"tip_distance": float(np.linalg.norm(a[far, :3] - b[far, :3])), "angle": worst,
                               "tip_shift": (a[far, 3:] - b[far, 3:]).round(4).tolist()}
            chain["free"] = {"tip_distance": other["settled"]["tip_distance"], "angle": other["settled"]["angle"],
                             "walk": other.get("walk"), "tip_settled": other.get("tip_settled"),
                             "back": max(other.get("bow", {}).get("return_distance") or 0.0, (other.get("walk") or {}).get("left") or 0.0),
                             "restless": bool(other["settled"].get("unsettled") and other["settled"]["speed"] > RESTLESS_SPEED)}
    result["findings"] = findings(result)
    return result


def _measure_chain(chain: dict, data: np.ndarray, span: dict, rate: float, capped: set = frozenset()) -> None:
    local, body = data[:, :, :3], data[:, :, 3:]   # in the parent's frame / in the avatar's (x right, y up, z forward)
    parents = np.array(chain["parents"])
    count = len(parents)
    rest = local[0]
    edges = [(p, i) for i, p in enumerate(parents) if p >= 0 and np.linalg.norm(rest[i] - rest[p]) > 1e-5]
    along = np.zeros(count)
    for i in range(count):   # the SDK lists a bone after its parent
        if parents[i] >= 0:
            along[i] = along[parents[i]] + np.linalg.norm(rest[i] - rest[parents[i]])
    tips = [i for i in range(count) if i not in set(parents.tolist())]
    far = max(tips, key=lambda i: along[i])
    length = float(along[far])
    off = np.linalg.norm(local[:, tips] - rest[tips], axis=2).max(axis=1)   # per frame: furthest tip from rigid

    def angle(row: int) -> float:
        worst = 0.0
        for p, i in edges:
            now, built = local[row, i] - local[row, p], rest[i] - rest[p]
            size = np.linalg.norm(now) * np.linalg.norm(built)
            if size > 1e-12:
                worst = max(worst, float(np.degrees(np.arccos(np.clip(now @ built / size, -1.0, 1.0)))))
        return worst

    def speed(row: int) -> float:
        """The largest step of a tip on one frame over the third of a second before the row, as m/s: the same
        measure the check in Unity waits on, so a tip that shakes in place is not taken for one at rest."""
        back = max(row - int(rate / 3), 0)
        steps = np.diff(local[back:row + 1][:, tips], axis=0)
        return float(np.linalg.norm(steps, axis=2).max() * rate) if len(steps) else 0.0

    def window(first: int, stop: int, end: int, wait: str) -> dict:
        """A motion from row `first`, over at row `stop`, watched until row `end` (the end of the step `wait`).

        swing: how far the tip got from where it was before the motion, in the frame of the chain's parent.
        settle_time: after the motion is over, how long until the tip stays where it comes to rest.
        left: how far from where it was before the motion it comes to rest.
        unsettled: the wait ran to its longest and the tip was still moving."""
        before = local[first - 1, tips]
        swing = float(np.linalg.norm(local[first:end + 1][:, tips] - before, axis=2).max())
        away = np.linalg.norm(local[stop:end + 1][:, tips] - local[end, tips], axis=2).max(axis=1)
        late = np.nonzero(away > max(0.01, 0.1 * swing))[0]
        still_moving = speed(end)
        return {"peak": float(off[first:end + 1].max()), "swing": swing,
                "settle_time": 0.0 if len(late) == 0 else float(late[-1] + 1) / rate,
                "left": float(np.linalg.norm(local[end, tips] - before, axis=1).max()),
                "unsettled": bool(wait in capped and still_moving > 0.01), "end_speed": still_moving}

    chain["bone_count"] = count
    chain["length"] = length
    chain["moved"] = float(off.max())
    chain["root_rest"] = body[0, 0].round(4).tolist()
    chain["tip_rest"] = body[0, far].round(4).tolist()
    settled = None
    if "settle" in span:
        settled = span["settle"][1]
        chain["settled"] = {"tip_distance": float(off[settled]), "share": float(off[settled] / length) if length > 0 else 0.0,
                            "angle": angle(settled), "speed": speed(settled),
                            "seconds": (settled - span["settle"][0] + 1) / rate, "unsettled": "settle" in capped}
        # Where the tip went, in the avatar's axes: to its right, up, forward.
        chain["settled"]["tip_shift"] = (body[settled, far] - body[0, far]).round(4).tolist()
        chain["root_settled"] = body[settled, 0].round(4).tolist()
        chain["tip_settled"] = body[settled, far].round(4).tolist()
    if "walk" in span and "walk_wait" in span:
        chain["walk"] = window(span["walk"][0], span["walk"][1], span["walk_wait"][1], "walk_wait")
    if "head" in span and "head_wait" in span:
        chain["head"] = window(span["head"][0], span["head"][1], span["head_wait"][1], "head_wait")
    if "bow" in span and "bow_back_wait" in span:
        bow = window(span["bow"][0], span["bow_back"][1], span["bow_back_wait"][1], "bow_back_wait")
        chain["bow"] = {"peak": bow["peak"], "swing": bow["swing"], "unsettled": bow["unsettled"]}
        if settled is not None:
            end = span["bow_back_wait"][1]
            chain["bow"]["return_distance"] = float(np.linalg.norm(local[end, tips] - local[settled, tips], axis=1).max())


def findings(result: dict) -> list[dict]:
    """What is wrong with which chain, worst first: [{"prefab", "chain", "kind", "value", "limit", "unit"}].

    pushed:    standing still, colliders hold the tip further than max(2 cm, 15 % of the chain) from where it rests
               without them, or turn a bone more than 25 degrees (needs the collider-free twin, "compare")
    displaced: the same measured from the pose the chain was built in, when there is no twin to compare with
    restless:  standing still, the tip never comes to rest
    trails:    a step forward leaves the tip behind by most of the step and half the chain's length
    slow:      after walking or turning the head, the tip needs more than 2.5 s to come to rest
    stuck:     after a step, or after bowing and straightening up, the tip is not back where it had been
    inert:     nothing in the chain ever moved (a chain of one bone has nothing to swing)"""
    found = []
    step = float(result.get("walk_distance") or DEFAULTS["walk_distance"])
    for prefab in result["prefabs"]:
        if prefab.get("twin_of"):
            continue
        for chain in prefab["chains"]:
            def add(kind: str, value: float, limit: float, unit: str, **more) -> None:
                found.append({"prefab": prefab["name"], "chain": chain["name"], "kind": kind,
                              "value": round(float(value), 4), "limit": round(float(limit), 4), "unit": unit, **more})

            reach = max(DISPLACED_M, DISPLACED_SHARE * chain["length"])
            if chain["moved"] < INERT_M:
                # One bone without an end point has nothing to swing ("inert", expected). Several bones that
                # never moved mean the simulation did not take the chain ("frozen", a fault).
                add("inert" if chain["bone_count"] <= 1 else "frozen", chain["moved"], INERT_M, "m")
                continue
            settled = chain.get("settled")
            free = chain.get("free") or {}
            # Without a twin to compare with (none played, or the chain is missing in it): from the built pose.
            measure, kind = (chain["pushed"], "pushed") if "pushed" in chain else (settled, "displaced")
            if measure:
                by_distance, by_angle = measure["tip_distance"] / reach, measure["angle"] / DISPLACED_ANGLE
                where = {"tip_shift": measure["tip_shift"], "parent_turn": (settled or {}).get("parent_turn", 0.0),
                         "colliders": chain.get("colliders", [])}
                if by_distance > 1 and by_distance >= by_angle:
                    add(kind, measure["tip_distance"], reach, "m", **where)
                elif by_angle > 1:
                    add(kind, measure["angle"], DISPLACED_ANGLE, "deg", **where)
            if settled and settled.get("unsettled") and settled["speed"] > RESTLESS_SPEED:
                add("restless", settled["speed"], RESTLESS_SPEED, "m/s", also_free=bool(free.get("restless")))
            walk = chain.get("walk")
            if walk:
                long_limit = max(TRAIL_OF_STEP * step, TRAIL_OF_LENGTH * chain["length"])
                short_limit = max(TRAIL_SHORT * chain["length"], TRAIL_LEAST)
                if walk["swing"] > min(long_limit, short_limit):
                    add("trails", walk["swing"], min(long_limit, short_limit), "m")
            times = {name: (float("inf") if chain[name].get("unsettled") else chain[name]["settle_time"])
                     for name in ("walk", "head") if name in chain}
            if times and max(times.values()) > SLOW_SECONDS:
                after = max(times, key=times.get)
                shown = chain[after]["settle_time"] if times[after] == float("inf") else times[after]
                add("slow", shown, SLOW_SECONDS, "s", after=after, unsettled=times[after] == float("inf"))
            back = max(chain.get("bow", {}).get("return_distance") or 0.0, (walk or {}).get("left") or 0.0)
            if back > reach:
                add("stuck", back, reach, "m", also_free=bool(free.get("back", 0.0) > reach))
    found.sort(key=lambda f: 0.0 if f["kind"] == "inert" else (-1e9 if f["kind"] == "frozen" else -f["value"] / f["limit"]))
    return found


def findings_table(found: list[dict]) -> str:
    if not found:
        return "no findings"
    lines = [f"{'chain':32s} {'kind':10s} {'value':>8s} {'limit':>8s} unit"]
    several = len({f["prefab"] for f in found}) > 1
    for f in found:
        note = f"  after the {f['after']}" + (", and still moving" if f.get("unsettled") else "") if "after" in f else ""
        if "tip_shift" in f:
            note = "  tip went {:+.2f} right, {:+.2f} up, {:+.2f} forward".format(*f["tip_shift"])
            if f["parent_turn"] >= 5:
                # Not a fault by itself: what hangs from a lowered arm should not turn with the arm.
                note += f"; the pose turned its parent {f['parent_turn']:.0f} deg"
        if several:
            note += f"  [{f['prefab']}]"
        lines.append(f"{f['chain'][:32]:32s} {f['kind']:10s} {f['value']:8.3f} {f['limit']:8.3f} {f['unit']}{note}")
    return "\n".join(lines)


def chains_table(prefab: dict) -> str:
    """Every chain of one prefab on a line: its settings and what it did.

    hang: how far the tip rests from the pose it was built in; push: how far the colliders hold it from where it
    rests without them; walk/head: furthest from where it was before the motion, and seconds until at rest."""
    head = (f"{'chain':28s} {'n':>2s} {'len':>5s} {'pull':>5s} {'spr':>5s} {'grav':>5s} {'imm':>5s} {'col':>3s} |"
            f" {'hang m':>6s} {'push m':>6s} {'deg':>5s} | {'walk m':>6s} {'s':>5s} | {'head m':>6s} {'s':>5s} |"
            f" {'bow m':>6s} {'back m':>6s}")
    lines = [head]

    def seconds(part: dict) -> str:
        return "  >" + f"{part.get('settle_time', 0):<3.0f}"[:3] if part.get("unsettled") else f"{part.get('settle_time', 0):5.1f}"

    for c in prefab["chains"]:
        s, w, h, b, p = c.get("settled", {}), c.get("walk", {}), c.get("head", {}), c.get("bow", {}), c.get("pushed")
        push = f"{p['tip_distance']:6.3f} {p['angle']:5.1f}" if p else f"{'':6s} {s.get('angle', 0):5.1f}"
        lines.append(
            f"{c['name'][:28]:28s} {c['bone_count']:2d} {c['length']:5.2f} {c['pull']:5.2f} {c['spring']:5.2f} {c['gravity']:5.2f}"
            f" {c['immobile']:5.2f} {c['collider_count']:3d} | {s.get('tip_distance', 0):6.3f} {push} |"
            f" {w.get('swing', 0):6.3f} {seconds(w)} | {h.get('swing', 0):6.3f} {seconds(h)} |"
            f" {b.get('swing', 0):6.3f} {b.get('return_distance', 0):6.3f}")
    return "\n".join(lines)


def sheet(result: dict, path: str | Path, shots: tuple[str, ...] = ("rest", "settled", "walk_peak"),
          views: tuple[str, ...] = ("front", "back"), height: int = 640) -> Path:
    """One picture for a person to look at: per prefab a row per view, a column per moment."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    blocks = []
    for prefab in result["prefabs"]:
        if prefab.get("twin_of"):
            continue
        files = {shot["name"]: shot["files"] for shot in prefab["shots"]}
        rows = []
        for view in views:
            cells = []
            for shot in shots:
                if shot not in files or view not in files[shot]:
                    continue
                picture = Image.open(files[shot][view]).convert("RGB")
                picture = picture.resize((round(picture.width * height / picture.height), height), Image.LANCZOS)
                ImageDraw.Draw(picture).text((10, 8), f"{prefab['name']}  {shot.replace('_', ' ')}  {view}", fill=(255, 255, 255), font=font)
                cells.append(picture)
            if cells:
                row = Image.new("RGB", (sum(c.width for c in cells), height))
                x = 0
                for cell in cells:
                    row.paste(cell, (x, 0))
                    x += cell.width
                rows.append(row)
        blocks.extend(rows)
    if not blocks:
        raise RuntimeError("The sway result has no pictures to put on a sheet.")
    page = Image.new("RGB", (max(b.width for b in blocks), sum(b.height for b in blocks)), (128, 128, 128))
    y = 0
    for block in blocks:
        page.paste(block, (0, y))
        y += block.height
    path = Path(path)
    page.save(path)
    return path


# ---------------------------------------------------------------------------------------------------------
# Check and mend: what the conversion does after a package is built.

# A chain that answers too slowly is played with pull and gravity times these, the smallest that helps is kept.
# Both together leave where the chain hangs unchanged and only make it get there sooner.
CALM_SCALES = (3.0, 8.0, 16.0)
# No factor cleared the finding: the best one is still kept when it takes off this share of the swing or of the settling time.
PARTLY_BETTER = 0.25
SLOW_KINDS, COLLIDER_KINDS = {"slow", "trails"}, {"pushed", "displaced", "restless", "stuck"}
KIND_WORDS = {
    "pushed": "pushed out of place by body colliders", "displaced": "out of place at rest", "restless": "never comes to rest",
    "trails": "trails behind like something weightless", "slow": "slow to come to rest", "stuck": "does not come back after a motion",
    "inert": "cannot move", "frozen": "was not simulated at all",
}


def plan_for(result: dict) -> dict:
    """{prefab name: {chain: {"kinds": [...], "collision": False}, ...}} for the findings that can be mended."""
    plan: dict = {}
    for finding in result["findings"]:
        if finding["kind"] not in SLOW_KINDS | COLLIDER_KINDS:
            continue
        entry = plan.setdefault(finding["prefab"], {}).setdefault(finding["chain"], {"kinds": [], "quicker": False})
        entry["kinds"].append(finding["kind"])
        # Colliders are blamed only when the chain does not do the same without them.
        if finding["kind"] in COLLIDER_KINDS and not finding.get("also_free"):
            entry["collision"] = False
        else:
            entry["quicker"] = True
    return plan


def apply_plan(recipe_dir: str | Path, changes: dict) -> list[dict]:
    """Write the changes for one outfit into its recipe.json. Returns per chain what was done ("line": in words)."""
    path = Path(recipe_dir) / "recipe.json"
    recipe = json.loads(path.read_text(encoding="utf-8"))
    lines = []
    for bone in recipe.get("physbones", []):
        change = changes.get(bone["root"])
        if not change:
            continue
        why = ", ".join(KIND_WORDS[k] for k in dict.fromkeys(change["kinds"]))
        done = []
        if change.get("collision") is False and bone.get("colliders"):
            bone["colliders"] = []
            done.append("its colliders taken off")
        factor = change.get("scale")
        if factor and factor > 1.0:
            bone["pull"] = round(min(1.0, bone["pull"] * factor), 4)
            if bone.get("pull_by_depth"):
                bone["pull_by_depth"] = [round(min(1.0, v * factor), 4) for v in bone["pull_by_depth"]]
            if bone.get("version") == "1.0":
                bone["gravity"] = round(min(1.0, bone["gravity"] * factor), 4)
            done.append(f"made {factor:g} times quicker to answer")
            if change.get("partial"):
                was, now = change["partial"]
                done.append(f"better (swing {was[0]:.2f} -> {now[0]:.2f} m, at rest after {was[1]:.1f} -> {now[1]:.1f} s) but still over the limit")
        if not done and change.get("quicker"):
            lines.append({"chain": bone["root"], "kinds": list(dict.fromkeys(change["kinds"])), "unresolved": True,
                          "line": f"{bone['root']}: {why} -> nothing that was tried helped; left as it is"})
        if done:
            bone["mended"] = {"why": change["kinds"], "scale": factor, "collision": change.get("collision", True)}
            lines.append({"chain": bone["root"], "kinds": list(dict.fromkeys(change["kinds"])), "scale": factor if factor and factor > 1.0 else None,
                          "collision_off": "its colliders taken off" in done, **({"partly": True} if change.get("partial") else {}),
                          "line": f"{bone['root']}: {why} -> " + " and ".join(done)})
    recipe.setdefault("sway_notes", []).extend("Sway check: " + item["line"] for item in lines)
    path.write_text(json.dumps(recipe, ensure_ascii=False, indent=1), encoding="utf-8")
    return lines


def check_and_mend(settings: dict, outfits: list[dict], work: str | Path, rebuild: Callable[[], None] | None = None,
                   log: Callable[[str], None] = print, profile_name: str | None = None, mend: bool = True) -> dict:
    """Play the built outfits, mend what the findings allow, build again and play again.

    outfits: [{"name", "prefab" (asset path in the builder project), "recipe" (folder)}].
    rebuild: builds the package again from the recipes; without it nothing is mended.
    Returns {"result": the last sway result, "findings", "mended": {outfit name: [lines]}, "sheet": Path | None,
             "first_findings": the findings before mending}."""
    work = Path(work)
    assets = [o["prefab"] for o in outfits]
    by_prefab_name = {}
    first = run(settings, make_job(settings, assets, work / "first", profile_name), work / "first", log)
    for entry, outfit in zip([p for p in first["prefabs"] if not p.get("twin_of")], outfits):
        by_prefab_name[entry["name"]] = outfit
    result, mended, error = first, {}, None
    plan = plan_for(first) if mend and rebuild else {}
    try:
        if plan:
            chains = {p["name"]: {c["name"]: c for c in p["chains"]} for p in first["prefabs"]}
            slow = {name: [c for c, change in changes.items() if change["quicker"]] for name, changes in plan.items()}
            if any(slow.values()):
                # Try the quicker settings on the slow chains, all levels in one session.
                tries, labels = [], []
                for level, factor in enumerate(CALM_SCALES):
                    for name, names in slow.items():
                        tune = {}
                        for chain in names:
                            c = chains[name][chain]
                            # Pull stays well under 1 (at 1 a bone no longer sways), gravity within its range.
                            room = min(0.6 / max(c["pull"], 1e-4), 1.0 / max(abs(c["gravity"]), 1e-4) if c["version"] == "1.0" else 1e9)
                            scale = round(min(factor, room), 3)
                            before = round(min(CALM_SCALES[level - 1], room), 3) if level else 1.0
                            if scale > 1.05 and scale > before:
                                tune[chain] = {"scale": scale, **({"collision": False} if plan[name][chain].get("collision") is False else {})}
                        if tune:
                            tries.append((by_prefab_name[name]["prefab"], tune))
                            labels.append(name)
                if tries:
                    job = make_job(settings, [asset for asset, _ in tries], work / "tries", profile_name, compare=False)
                    for entry, (_, tune) in zip(job["prefabs"], tries):
                        entry["tune"], entry["pictures"] = tune, False
                    tried = run(settings, job, work / "tries", log)
                    seen: dict = {}
                    for entry, (_, tune), name in zip(tried["prefabs"], tries, labels):
                        bad = {f["chain"] for f in tried["findings"] if f["prefab"] == entry["name"] and f["kind"] in SLOW_KINDS | {"restless", "stuck", "frozen"}}
                        walks = {c["name"]: c.get("walk") or {} for c in entry["chains"]}
                        for chain, change in tune.items():
                            target = plan[name][chain]
                            swing, settle = walks.get(chain, {}).get("swing", 0.0), walks.get(chain, {}).get("settle_time", 0.0)
                            # Kept: the smallest factor that clears the finding and leaves the chain swaying.
                            if "scale" not in target and chain not in bad and swing > 0.003:
                                target["scale"] = change["scale"]
                            if swing > 0.003 and not {f["kind"] for f in tried["findings"] if f["prefab"] == entry["name"] and f["chain"] == chain} & {"restless", "stuck", "frozen"}:
                                seen.setdefault((name, chain), []).append((swing, settle, change["scale"]))
                    # Nothing cleared it: the factor that helps most is still better than leaving the chain as it was,
                    # as long as the report keeps saying that it is over the limit.
                    for (name, chain), played in seen.items():
                        target = plan[name][chain]
                        if "scale" in target:
                            continue
                        was = chains[name][chain].get("walk") or {}
                        was = (was.get("swing", 0.0), was.get("settle_time", 0.0))
                        swing, settle, scale = min(played)
                        if swing <= was[0] * (1 - PARTLY_BETTER) or (settle <= was[1] * (1 - PARTLY_BETTER) and swing <= was[0]):
                            target["scale"], target["partial"] = scale, (was, (swing, settle))
            changed = False
            for name, changes in plan.items():
                outfit = by_prefab_name[name]
                lines = apply_plan(outfit["recipe"], changes)
                if lines:
                    mended[outfit["name"]] = lines
                    changed = changed or any(not item.get("unresolved") for item in lines)
                    for item in lines:
                        log(f"  sway, {outfit['name']}: {item['line']}")
            if changed:
                rebuild()
                result = run(settings, make_job(settings, assets, work / "final", profile_name), work / "final", log)
    except Exception as failure:   # what was found and changed so far must still reach the report
        error = str(failure)
        log(f"Sway check stopped part-way: {error[:300]}")
    picture = None
    try:
        picture = sheet(result, work / "sway_sheet.jpg", shots=("settled", "walk_peak"), views=("front", "left"), height=520)
    except (RuntimeError, OSError):
        pass
    return {"result": result, "findings": result["findings"], "first_findings": first["findings"], "mended": mended, "sheet": picture,
            **({"error": error} if error else {})}


def summary_lines(found: list[dict], limit: int = 12) -> list[str]:
    """The findings in words, for the log."""
    lines = []
    for f in found[:limit]:
        if f["kind"] == "inert":
            continue
        more = ">" if f.get("unsettled") else ""
        lines.append(f"{f['prefab']} {f['chain']}: {KIND_WORDS.get(f['kind'], f['kind'])} ({more}{f['value']:.2f} {f['unit']}, limit {f['limit']:.2f})")
    if len(found) > limit:
        lines.append(f"... and {len(found) - limit} more")
    return lines


KIND_KOREAN = {
    "pushed": "충돌체에 밀려 제자리를 벗어남", "displaced": "기본 위치에서 벗어남", "restless": "멈추지 않고 계속 움직임",
    "trails": "이동할 때 무게 없이 뒤로 끌려감", "slow": "멈추는 데 오래 걸림", "stuck": "동작 뒤 제자리로 돌아오지 않음",
    "inert": "움직일 수 없음", "frozen": "물리가 전혀 적용되지 않음",
}


def report_html(outcome: dict | None, picture: str | None = None) -> str:
    """The sway check as a section of report.html (Korean, for the user)."""
    import html

    if not outcome:
        return ("<h2>흔들림 검사</h2><p>이번 변환에서는 흔들림 검사를 하지 않았습니다. 머리카락·치마·리본이 VRChat에서 "
                "어떻게 움직이는지는 확인되지 않은 상태입니다.</p>")
    if outcome.get("error") and "result" not in outcome:
        return ("<h2>흔들림 검사</h2><div class='warn'>흔들림 검사를 실행하지 못했습니다: " + html.escape(str(outcome["error"])[:600])
                + "<br>머리카락·치마·리본의 움직임은 확인되지 않은 상태입니다.</div>")
    result = outcome["result"]
    chains = sum(len(p["chains"]) for p in result["prefabs"] if not p.get("twin_of"))
    parts = ["<h2>흔들림 검사</h2>",
             f"<p>만든 프리팹을 VRChat SDK {html.escape(str(result.get('sdk') or ''))}의 PhysBone 코드로 실제 재생해 흔들림 줄 {chains}개를 "
             "쟀습니다. 순서: 팔 내림 → 가만히 서기 → 앞으로 한 걸음 → 고개 돌림 → 숙였다 펴기. 같은 프리팹을 충돌체 없이도 "
             "재생해, 충돌체가 줄을 밀어내는지 따로 봅니다.</p>"]
    if outcome.get("error"):
        parts.append("<div class='warn'>검사가 중간에 멈췄습니다: " + html.escape(str(outcome["error"])[:600]) + "<br>아래는 멈추기 전까지의 "
                     "결과입니다. 자동으로 고친 내용이 있어도 패키지에 반영됐는지, 고친 뒤 괜찮은지는 확인되지 않았습니다.</div>")
    cut = sorted({w for p in result["prefabs"] if not p.get("twin_of") for w in p.get("waits_cut_short", [])})
    if cut:
        parts.append("<div class='warn'>가장 긴 대기 시간(15초)이 지나도 움직임이 멈추지 않은 구간이 있습니다: " + html.escape(", ".join(cut)) + "</div>")
    lost = sorted({b for p in result["prefabs"] for b in p.get("missing_bones", [])})
    if lost:
        parts.append("<div class='warn'>프리팹에 없어서 움직여 보지 못한 뼈: " + html.escape(", ".join(lost)) + "</div>")
    mended = outcome.get("mended") or {}
    if mended:
        rows = []
        for outfit, items in mended.items():
            for item in items:
                did = []
                if item.get("scale"):
                    did.append(f"반응을 {item['scale']:g}배 빠르게(늘어지는 모양은 그대로)")
                if item.get("collision_off"):
                    did.append("이 줄의 충돌체를 뺌")
                if item.get("partly"):
                    did.append("나아졌지만 아직 기준을 넘음(아래 표)")
                if item.get("unresolved"):
                    did.append("시도한 값으로는 나아지지 않아 그대로 둠")
                rows.append(f"<tr><td>{html.escape(outfit)}</td><td>{html.escape(item['chain'])}</td>"
                            f"<td>{html.escape(', '.join(KIND_KOREAN.get(k, k) for k in item['kinds']))}</td><td>{html.escape(', '.join(did))}</td></tr>")
        parts.append("<p>처음 검사에서 걸린 줄은 아래처럼 자동으로 고친 뒤 다시 빌드하고 다시 검사했습니다.</p>"
                     "<table><tr><th>코디</th><th>줄</th><th>걸린 이유</th><th>고친 내용</th></tr>" + "".join(rows) + "</table>")
    found = [f for f in outcome["findings"] if f["kind"] != "inert"]
    if found:
        rows = "".join(f"<tr><td>{html.escape(f['prefab'])}</td><td>{html.escape(f['chain'])}</td><td>{html.escape(KIND_KOREAN.get(f['kind'], f['kind']))}</td>"
                       f"<td class='num'>{'&gt;' if f.get('unsettled') else ''}{f['value']:.2f} {html.escape(f['unit'])}{' (계속 움직임)' if f.get('unsettled') else ''}</td>"
                       f"<td class='num'>{f['limit']:.2f}</td></tr>" for f in found)
        parts.append("<div class='warn'>아직 걸리는 줄이 있습니다. overrides.json의 sway 항목에 표의 줄 이름으로 값을 적어 바꿀 수 있습니다. "
                     "예: {\"sway\": {\"KK_joint2_3\": {\"pull\": 0.3}}}, 충돌을 끄려면 {\"collision\": false}.</div>"
                     "<table><tr><th>코디</th><th>줄</th><th>문제</th><th>측정값</th><th>기준</th></tr>" + rows + "</table>")
    else:
        parts.append("<p><b>마지막 검사에서 걸린 줄이 없습니다.</b> 기준: 서 있을 때 충돌체가 줄 끝을 2cm 또는 줄 길이의 15% 넘게 "
                     "밀지 않을 것, 한 걸음 뒤 2.5초 안에 멈출 것, 걸음의 60%(짧은 줄은 제 길이의 70%) 넘게 뒤처지지 않을 것, 숙였다 펴면 제자리로 돌아올 것.</p>")
    if picture:
        parts.append(f"<p>가만히 선 모습과, 한 걸음 걸었을 때 가장 많이 흔들린 순간입니다(반투명 덩어리는 충돌체).</p>"
                     f"<img src='{html.escape(picture)}' style='max-width:100%'>")
    parts.append("<p>검사는 60fps, 프리팹 단독(아바타 본체의 PhysBone·애니메이션 없음)으로 합니다. VRChat 안에서의 느낌은 직접 확인이 필요합니다.</p>")
    return "".join(parts)


def for_package(settings: dict, built: dict, recipes: dict, work: str | Path, rebuild: Callable[[], dict] | None,
                log: Callable[[str], None], folder: Path, profile_name: str | None = None) -> dict:
    """What the converters call after a build. built: the builder's result; recipes: {outfit name: recipe folder}.
    Never raises: a check that cannot run is reported, the package stays as built."""
    import shutil

    try:
        outfits = [{"name": o["name"], "prefab": o["prefab"], "recipe": recipes[o["name"]]}
                   for o in built.get("outfits", []) if o.get("prefab") and o.get("physbones") and o["name"] in recipes]
        if not outfits:
            return {}
        log("Sway check: playing the outfit with VRChat's PhysBone code.")
        outcome = check_and_mend(settings, outfits, work, rebuild, log, profile_name)
        found = [f for f in outcome["findings"] if f["kind"] != "inert"]
        before = [f for f in outcome["first_findings"] if f["kind"] != "inert"]
        log(f"Sway check: {len(before)} finding(s) at first, {len(found)} after mending." if outcome["mended"]
            else f"Sway check: {len(found)} finding(s).")
        for line in summary_lines(found):
            log("  " + line)
        try:
            if outcome.get("sheet"):
                shutil.copyfile(outcome["sheet"], Path(folder) / "sway.jpg")
                outcome["picture"] = "sway.jpg"
        except OSError:
            pass   # the picture is an extra
        return outcome
    except Exception as error:   # the check is a safeguard; it must not cost the user the package
        log(f"Sway check could not run: {str(error)[:400]}")
        return {"error": str(error)}
