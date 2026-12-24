"""Developer shortcut: fit one or more outfits of an already exported bundle and build the package."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from kk2vrc import recipe, settings as settings_module, unity_build  # noqa: E402
from kk2vrc.bundle import Bundle  # noqa: E402
from kk2vrc.fit import Fitter  # noqa: E402
from kk2vrc.profile import Profile  # noqa: E402

bundle_dir, outfits, output = Path(sys.argv[1]), [int(x) for x in sys.argv[2].split(",")], Path(sys.argv[3])
skip_unity = "--no-unity" in sys.argv
settings = settings_module.load()
work = bundle_dir.parent.parent
bundle = Bundle(bundle_dir)
profile = Profile(ROOT / "profiles" / settings["default_profile"])
fitter = Fitter(bundle, profile)
entries = []
for index in outfits:
    fitted = fitter.fit_outfit(index)
    folder = work / "fit" / f"outfit_{index:02d}"
    recipe.write(fitted, folder)
    entries.append({"name": f"{bundle.name}_{index:02d}", "label": f"{bundle.name} {index}", "recipe": str(folder)})
    print(f"outfit {index}: {len(fitted.meshes)} meshes, {len(fitted.bones)} bones")
if not skip_unity:
    job = {
        "package_root": f"{settings['package_root']}/{bundle.name}",
        "output": str(output / f"{bundle.name}.unitypackage"),
        "texture_max": settings["texture_max"], "look": "avatar", "outfits": entries,
        "reference": {"cloth": unity_build.reference_look(profile, "cloth"), "hair": unity_build.reference_look(profile, "hair")},
    }
    started = time.time()
    result = unity_build.run_builder(settings, job, work / "unity")
    count = unity_build.stable_guids(Path(result["output"]), bundle.name)
    print(json.dumps({k: v for k, v in result.items()}, ensure_ascii=False, indent=1))
    print("assets in package:", count, "size MB:", round(Path(result["output"]).stat().st_size / 1e6, 1))
