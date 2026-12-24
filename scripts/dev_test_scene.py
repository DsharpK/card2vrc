"""Developer shortcut: copy the open scene to a test scene, drop an outfit prefab on the avatar there, write the
hierarchy down, build the avatar with Modular Avatar on a throw-away copy and photograph it.

    python scripts/dev_test_scene.py <prefab asset path> <scene asset path to create> <output folder>
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from kk2vrc import settings as settings_module, unity_dev  # noqa: E402

prefab, target, output = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
settings = settings_module.load()
config = json.loads((ROOT / "profiles" / settings["default_profile"] / "config.json").read_text(encoding="utf-8"))
arms = [{"bone": "LeftUpperArm", "axis": [0, 0, 1], "angle": 70}, {"bone": "RightUpperArm", "axis": [0, 0, 1], "angle": -70}]
check = {"output": str(output), "size": 1100, "gray_body": "--color" not in sys.argv, "bake": True, "pose": arms, "height": 1.3,
         "shots": [{"name": "front", "yaw": 0}, {"name": "left", "yaw": 90}, {"name": "back", "yaw": 180},
                   {"name": "upper", "yaw": 25, "center": 0.78, "span": 0.5, "aspect": 1.0}]}
started = time.time()
result = unity_dev.request(settings["avatar_project"], "test_scene", timeout=1500, target=target, prefab=prefab,
                           avatar=config["avatar_root"], depth=3, check=check)
output.mkdir(parents=True, exist_ok=True)
(output / "hierarchy.txt").write_text(result.pop("hierarchy", ""), encoding="utf-8")
(output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
bake = result.get("check", {}).get("bake", {})
print(f"{time.time() - started:.0f} s; removed {result.get('removed')}; open scene {result.get('active_scene')} dirty={result.get('active_dirty')}")
print({key: value for key, value in bake.items() if key != "menu"})
