"""Developer loop for the sheet path's 3D step, without Unity: sheet folder -> recipe -> Blender pictures -> numbers.

    python scripts/dev_sheet3d_fit.py <sheet folder> <out folder> [--before] [--shots views,feet,sides] [--no-verify] [--no-render]

--before: use work/sheet3d/sheet_before.py (sheet.py as it was before this work) instead of kk2vrc/sheet.py.
Writes <out>/recipe, <out>/preview/*.png, <out>/metrics.json, <out>/fit.log.
"""
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf-8", errors="replace")

args = [a for a in sys.argv[1:] if not a.startswith("--")]
flags = [a for a in sys.argv[1:] if a.startswith("--")]
folder, out = Path(args[0]), Path(args[1])
shots = "views"
for i, a in enumerate(sys.argv):
    if a == "--shots":
        shots = sys.argv[i + 1]
        args = [x for x in args if x != shots]
out.mkdir(parents=True, exist_ok=True)

if "--before" in flags:
    spec = importlib.util.spec_from_file_location("kk2vrc.sheet_before", ROOT / "work" / "sheet3d" / "sheet_before.py")
    sheet = importlib.util.module_from_spec(spec)
    sys.modules["kk2vrc.sheet_before"] = sheet
    spec.loader.exec_module(sheet)
else:
    from kk2vrc import sheet
from kk2vrc import recipe, verify  # noqa: E402
from kk2vrc.fit import Fitter  # noqa: E402
from kk2vrc.pipeline import DEFAULT_OVERRIDES, ROOT as _R, load_settings  # noqa: E402
from kk2vrc.profile import Profile  # noqa: E402

lines = []


def log(text):
    print(text, flush=True)
    lines.append(str(text))


started = time.time()
settings = load_settings()
recipe_dir = out / "recipe"
if recipe_dir.exists():
    import shutil
    shutil.rmtree(recipe_dir)
recipe_dir.mkdir(parents=True)
if hasattr(sheet, "fit"):
    made = sheet.fit(folder, recipe_dir, log=log, pose_check="--no-verify" not in flags)
    info, fitted, profile = made["info"], made["fitted"], made["profile"]
else:
    info, layers = sheet.load(folder)
    profile = Profile(ROOT / "profiles" / (info.get("profile") or settings["default_profile"]))
    bundle = sheet.SheetBundle(info.get("name") or folder.name, recipe_dir)
    fitter = Fitter.avatar_only(profile, bundle, log=lambda text: None)
    log(f"Sheet: {info.get('name')} - {len(layers)} layers")
    fitted = sheet.build(fitter, layers, bundle, recipe_dir / "textures", log, arms_down=float(info.get("arms_down", 0.0)))
    groups = sheet._groups(fitted)
    checked = None
    if "--no-verify" not in flags:
        checked = verify.run(fitted, log)
    recipe.write(fitted, recipe_dir, dict(DEFAULT_OVERRIDES), groups=groups, checked=checked.summary() if checked else None)
log(f"fit done in {time.time() - started:.0f} s; meshes: " + ", ".join(f"{m.name}={m.stats.get('triangles')}" for m in fitted.meshes))
log("sway: " + json.dumps([{k: s[k] for k in ("root", "bones", "pull", "immobile") if k in s} for s in getattr(fitted, "more_sway", [])]))

try:
    import dev_sheet3d_metrics
    numbers = dev_sheet3d_metrics.measure(recipe_dir, profile)
    (out / "metrics.json").write_text(json.dumps(numbers, ensure_ascii=False, indent=1), encoding="utf-8")
    for line in dev_sheet3d_metrics.lines(numbers):
        log(line)
except Exception as error:  # noqa: BLE001
    import traceback
    log("metrics failed: " + traceback.format_exc())

if "--no-render" not in flags:
    command = [settings["blender_exe"], "-b", "--factory-startup", "--python", str(ROOT / "scripts" / "dev_sheet3d_preview.py"),
               "--", str(recipe_dir), str(profile.folder), str(out / "preview"), "900", "clothes,hair,accessory", shots]
    done = subprocess.run(command, capture_output=True, timeout=900, check=False)
    text = done.stdout.decode("utf-8", "replace")
    log("render: " + ("ok" if "PREVIEW_DONE" in text else "FAILED\n" + text[-3000:] + done.stderr.decode("utf-8", "replace")[-2000:]))
log(f"all done in {time.time() - started:.0f} s")
(out / "fit.log").write_text("\n".join(lines), encoding="utf-8")
