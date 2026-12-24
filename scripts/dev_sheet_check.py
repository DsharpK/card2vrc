"""Developer shortcut: import a sheet's package into the open Unity project and photograph it on the avatar.

    python scripts/dev_sheet_check.py <package> <prefab asset path> <output png>
"""
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from kk2vrc import settings as settings_module, unity_dev  # noqa: E402

package, prefab, target = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve()
settings = settings_module.load()
project = settings["avatar_project"]
unity_dev.request(project, "import_package", path=str(package))
time.sleep(25)
for _ in range(30):
    try:
        unity_dev.request(project, "ping", timeout=20)
        break
    except Exception:
        time.sleep(4)
shots = target.parent / (target.stem + "_shots")
pictures = []
for pose, names in (("arms_down", ("front", "left", "back", "front_right", "upper")), ("sit", ("front", "left")), ("stride", ("front_right",))):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "dev_check.py"), prefab, str(shots), pose], check=True, capture_output=True)
    pictures += [Image.open(shots / f"{pose}_{name}.png") for name in names]
high = 900
pictures = [p.resize((p.width * high // p.height, high)) for p in pictures]
sheet = Image.new("RGB", (sum(p.width for p in pictures[:5]), high * 2), (82, 87, 97))
x = 0
for p in pictures[:5]:
    sheet.paste(p, (x, 0)); x += p.width
x = 0
for p in pictures[5:]:
    sheet.paste(p, (x, high)); x += p.width
sheet.save(target, quality=90)
print(target, sheet.size, unity_dev.request(project, "ping"))
