"""Developer shortcut: render an outfit prefab on a copy of the avatar in the open Unity project."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from kk2vrc import settings as settings_module, unity_dev  # noqa: E402

prefab, output = sys.argv[1], str(Path(sys.argv[2]).resolve())
pose_name = sys.argv[3] if len(sys.argv) > 3 else "rest"
gray = "--color" not in sys.argv
shapes = []
if "--recipe" in sys.argv:
    recipe = json.loads((Path(sys.argv[sys.argv.index("--recipe") + 1]) / "recipe.json").read_text(encoding="utf-8"))
    shapes = [{"path": s["mesh"], "shape": s["shape"], "value": s.get("value", 100)} for g in recipe["groups"]
              for s in g.get("set_shapes", []) + g.get("shrink", [])]
settings = settings_module.load()
config = json.loads((ROOT / "profiles" / settings["default_profile"] / "config.json").read_text(encoding="utf-8"))
POSES = {
    "rest": [],
    "arms_down": [{"bone": "LeftUpperArm", "axis": [0, 0, 1], "angle": 70}, {"bone": "RightUpperArm", "axis": [0, 0, 1], "angle": -70}],
    "arms_up": [{"bone": "LeftUpperArm", "axis": [0, 0, 1], "angle": -60}, {"bone": "RightUpperArm", "axis": [0, 0, 1], "angle": 60}],
    "sit": [{"bone": "LeftUpperLeg", "axis": [1, 0, 0], "angle": -85}, {"bone": "RightUpperLeg", "axis": [1, 0, 0], "angle": -85},
            {"bone": "LeftLowerLeg", "axis": [1, 0, 0], "angle": 85}, {"bone": "RightLowerLeg", "axis": [1, 0, 0], "angle": 85},
            {"bone": "LeftUpperArm", "axis": [0, 0, 1], "angle": 60}, {"bone": "RightUpperArm", "axis": [0, 0, 1], "angle": -60}],
    "stride": [{"bone": "LeftUpperLeg", "axis": [1, 0, 0], "angle": -40}, {"bone": "RightUpperLeg", "axis": [1, 0, 0], "angle": 30},
               {"bone": "LeftLowerLeg", "axis": [1, 0, 0], "angle": 30},
               {"bone": "LeftUpperArm", "axis": [0, 0, 1], "angle": 70}, {"bone": "RightUpperArm", "axis": [0, 0, 1], "angle": -70},
               {"bone": "LeftLowerArm", "axis": [1, 0, 0], "angle": -70}],
    "bow": [{"bone": "Spine", "axis": [1, 0, 0], "angle": 35}, {"bone": "Chest", "axis": [1, 0, 0], "angle": 25}, {"bone": "Head", "axis": [0, 1, 0], "angle": 35},
            {"bone": "LeftUpperArm", "axis": [0, 0, 1], "angle": 70}, {"bone": "RightUpperArm", "axis": [0, 0, 1], "angle": -70}],
}
ARMS_DOWN = [{"bone": "LeftUpperArm", "axis": [0, 0, 1], "angle": 70}, {"bone": "RightUpperArm", "axis": [0, 0, 1], "angle": -70}]
FINGERS = [f"{side}{finger}{part}" for side in ("Left", "Right") for finger in ("Index", "Middle", "Ring", "Little")
           for part in ("Proximal", "Intermediate", "Distal")]
POSES.update({
    "elbow": [{"bone": "LeftLowerArm", "axis": [0, 1, 0], "angle": 100}, {"bone": "RightLowerArm", "axis": [0, 1, 0], "angle": -100}],
    "knee": ARMS_DOWN + [{"bone": "LeftLowerLeg", "axis": [1, 0, 0], "angle": 100}],
    "neck": ARMS_DOWN + [{"bone": "Neck", "axis": [0, 1, 0], "angle": 20}, {"bone": "Head", "axis": [0, 1, 0], "angle": 40}],
    "fist": [{"bone": bone, "axis": [0, 0, 1], "angle": 75 if bone.startswith("Left") else -75} for bone in FINGERS],
})
CLOSE = {
    "elbow": [{"name": "elbow_front", "yaw": 0, "center": 0.74, "span": 0.36, "aspect": 1.0, "side": 0.28},
              {"name": "elbow_top", "yaw": 0, "pitch": 60, "center": 0.74, "span": 0.36, "aspect": 1.0, "side": 0.28},
              {"name": "elbow_back", "yaw": 180, "center": 0.74, "span": 0.36, "aspect": 1.0, "side": 0.28}],
    "knee": [{"name": "knee_side", "yaw": 90, "center": 0.24, "span": 0.42, "aspect": 1.0},
             {"name": "knee_front", "yaw": 20, "center": 0.24, "span": 0.42, "aspect": 1.0},
             {"name": "knee_back", "yaw": 160, "center": 0.24, "span": 0.42, "aspect": 1.0}],
    "neck": [{"name": "neck_front", "yaw": 0, "center": 0.80, "span": 0.3, "aspect": 1.0},
             {"name": "neck_side", "yaw": -70, "center": 0.80, "span": 0.3, "aspect": 1.0},
             {"name": "neck_back", "yaw": 180, "center": 0.80, "span": 0.3, "aspect": 1.0}],
    "fist": [{"name": "fist_front", "yaw": 0, "pitch": 10, "center": 0.73, "span": 0.2, "aspect": 1.0, "side": 0.5},
             {"name": "fist_top", "yaw": 0, "pitch": 70, "center": 0.73, "span": 0.2, "aspect": 1.0, "side": 0.5},
             {"name": "fist_below", "yaw": 0, "pitch": -60, "center": 0.73, "span": 0.2, "aspect": 1.0, "side": 0.5}],
}
POSES["legs"] = []
CLOSE["legs"] = [{"name": f"legs_{label}", "yaw": yaw, "center": 0.27, "span": 0.6, "aspect": 0.8}
                 for label, yaw in (("front", 0), ("left", 90), ("back", 180), ("right", -90), ("front_left", 40), ("front_right", -40))]
hide = config.get("hide_with_hair", []) + config.get("hide_with_head_accessories", []) + config.get("hide_with_tail", [])
shots = [
    {"name": f"{pose_name}_front", "yaw": 0}, {"name": f"{pose_name}_back", "yaw": 180},
    {"name": f"{pose_name}_left", "yaw": 90}, {"name": f"{pose_name}_front_right", "yaw": -40},
    {"name": f"{pose_name}_upper", "yaw": 15, "center": 0.80, "span": 0.5, "aspect": 1.0},
    {"name": f"{pose_name}_face", "yaw": 0, "center": 0.86, "span": 0.3, "aspect": 1.0},
    {"name": f"{pose_name}_face_side", "yaw": 70, "center": 0.86, "span": 0.3, "aspect": 1.0},
    {"name": f"{pose_name}_feet", "yaw": 35, "pitch": 15, "center": 0.07, "span": 0.2, "aspect": 1.3},
]
if pose_name in CLOSE:
    shots = CLOSE[pose_name]
if not gray:
    shots = [dict(shot, name="color_" + shot["name"]) for shot in shots]
result = unity_dev.request(settings["avatar_project"], "check", timeout=600, avatar=config["avatar_root"], prefabs=[prefab],
                           output=output, size=1300, height=1.36, gray_body=gray, hide=hide, shapes=shapes, hide_named=["VirtualLens2", "VirtualLens_Root", "_VirtualLens_Root"], pose=POSES[pose_name], shots=shots)
print(json.dumps({k: v for k, v in result.items() if k != "files"}, ensure_ascii=False))
