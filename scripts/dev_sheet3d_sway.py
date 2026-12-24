"""Sway experiments for the sheet path: one sheet folder fitted several times with other settings for its hanging
chains, all built as outfits of ONE package by the batch Unity builder and played by the sway check in ONE session,
without mending. Prints every hanging chain's numbers per variant.

    python scripts/dev_sheet3d_sway.py <sheet folder> <out folder> [--layers 01_scarf,02_dress] <variant> [<variant> ...]

variant:  label:NAME=value;NAME=value   (label alone = sheet.py as it is)
    HANG_BONES=5, HANG_JOINT=0.07, HANG_SLOW=0.6   constants of kk2vrc/sheet.py
    pull=0.15,0.2  (also spring, gravity, immobile, limit_angle)   HANG_SWAY[key] = (short chain, long chain)
Stops if a batch Unity is already running on the builder project. Never touches any other Unity.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf-8", errors="replace")

from kk2vrc import sheet, sway, unity_build  # noqa: E402
from kk2vrc.pipeline import load_settings  # noqa: E402

args = sys.argv[1:]
only = None
if "--layers" in args:
    at = args.index("--layers")
    only = set(args[at + 1].split(","))
    del args[at:at + 2]
folder, out, variants = Path(args[0]), Path(args[1]), args[2:] or ["asis"]
out.mkdir(parents=True, exist_ok=True)
settings = load_settings()
lines = []


def log(text):
    print(text, flush=True)
    lines.append(str(text))


def builder_running() -> bool:
    """Is a batch Unity at work on the builder project of this tool? (Other Unity editors are none of our business.)"""
    query = "Get-CimInstance Win32_Process -Filter \"Name='Unity.exe'\" | ForEach-Object { $_.CommandLine }"
    done = subprocess.run(["powershell", "-NoProfile", "-Command", query], capture_output=True, text=True, check=False)
    project = str(Path(settings["unity_builder_project"])).lower().replace("\\", "/")
    return any(project in line.lower().replace("\\", "/") for line in done.stdout.splitlines())


if builder_running():
    sys.exit("A batch Unity is already running on the builder project: not started.")

original = {key: getattr(sheet, key) for key in ("HANG_BONES", "HANG_JOINT", "HANG_SLOW")}
original_sway = dict(sheet.HANG_SWAY)
load = sheet.load
if only:
    def filtered(path):
        info, layers = load(path)
        return info, [layer for layer in layers if layer.name in only]
    sheet.load = filtered

started = time.time()
outfits, made = [], {}
for variant in variants:
    label, _, rest = variant.partition(":")
    for key, value in original.items():
        setattr(sheet, key, value)
    sheet.HANG_SWAY = dict(original_sway)
    for item in filter(None, rest.split(";")):
        key, value = item.split("=")
        if key in original:
            setattr(sheet, key, type(original[key])(float(value)))
        else:
            low, high = (float(v) for v in value.split(","))
            sheet.HANG_SWAY[key] = (low, high)
    recipe_dir = out / label / "recipe"
    if recipe_dir.exists():
        import shutil
        shutil.rmtree(recipe_dir)
    recipe_dir.mkdir(parents=True)
    quiet = []
    result = sheet.fit(folder, recipe_dir, log=quiet.append, pose_check=False)
    name = f"{result['name']}_{label}"
    chains = [{k: s.get(k) for k in ("root", "bones", "length", "hangs_from", "pull", "spring", "gravity", "immobile", "limit_angle")}
              for s in getattr(result["fitted"], "more_sway", []) if s.get("where") == "hanging cloth"]
    made[name] = {"variant": variant, "chains": chains}
    outfits.append({"name": name, "label": name, "recipe": str(recipe_dir)})
    log(f"{label}: fitted ({time.time() - started:.0f} s), hanging chains: " + json.dumps(chains))
    profile, info = result["profile"], result["info"]

package = out / "sway_test.unitypackage"
job = {
    "package_root": f"{settings.get('package_root', 'Assets/_KK2VRC')}/s3d_swaytest", "output": str(package),
    "texture_max": 1024, "look": "avatar", "outfits": outfits,
    "reference": {"cloth": unity_build.reference_look(profile, "cloth"), "hair": unity_build.reference_look(profile, "hair")},
}
built = unity_build.run_builder(settings, job, out / "unity", log)
todo = [{"name": o["name"], "prefab": o["prefab"], "recipe": made and next(x["recipe"] for x in outfits if x["name"] == o["name"])}
        for o in built.get("outfits", []) if o.get("prefab") and o.get("physbones")]
outcome = sway.check_and_mend(settings, todo, out / "sway", None, log, info.get("profile"), mend="--mend" in sys.argv)
step = float(outcome["result"].get("walk_distance") or sway.DEFAULTS["walk_distance"])
table = []
for prefab in outcome["result"]["prefabs"]:
    if prefab.get("twin_of"):
        continue
    log(f"== {prefab['name']}  ({made.get(prefab['name'], {}).get('variant', '')})")
    for chain in prefab["chains"]:
        walk, head, bow, settled = chain.get("walk") or {}, chain.get("head") or {}, chain.get("bow") or {}, chain.get("settled") or {}
        limit = min(max(sway.TRAIL_OF_STEP * step, sway.TRAIL_OF_LENGTH * chain["length"]), max(sway.TRAIL_SHORT * chain["length"], sway.TRAIL_LEAST))
        found = [f["kind"] for f in outcome["findings"] if f["prefab"] == prefab["name"] and f["chain"] == chain["name"]]
        row = {"prefab": prefab["name"], "chain": chain["name"], "bones": chain.get("bone_count"), "length": round(chain["length"], 3),
               "walk_swing": round(walk.get("swing", 0.0), 3), "trail_limit": round(limit, 3), "walk_settle_s": round(walk.get("settle_time", 0.0), 2),
               "walk_left": round(walk.get("left", 0.0), 3), "bow_swing": round(bow.get("swing", 0.0), 3), "bow_peak": round(bow.get("peak", 0.0), 3),
               "head_swing": round(head.get("swing", 0.0), 3), "settled_off": round(settled.get("tip_distance", 0.0), 3), "findings": found}
        table.append(row)
        log(f"  {chain['name'][:34]:34s} bones {row['bones']:2d} len {row['length']:.2f}  walk swing {row['walk_swing']:.3f} (limit {row['trail_limit']:.2f}) "
            f"settle {row['walk_settle_s']:.1f}s  bow swing {row['bow_swing']:.3f}  rest off {row['settled_off']:.3f}  {','.join(found)}")
(out / "sway_table.json").write_text(json.dumps({"variants": made, "rows": table, "findings": outcome["findings"]}, ensure_ascii=False, indent=1), encoding="utf-8")
log(f"all done in {time.time() - started:.0f} s; sway sheet: {outcome.get('sheet')}")
(out / "sway.log").write_text("\n".join(lines), encoding="utf-8")
