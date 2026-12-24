"""Developer shortcut: pose check of fitted outfits, printed. python -I scripts/dev_verify.py <bundle> <outfits> [heel]"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from kk2vrc import assemble, cover, verify  # noqa: E402
from kk2vrc.bundle import Bundle  # noqa: E402
from kk2vrc.fit import Fitter  # noqa: E402
from kk2vrc.profile import Profile  # noqa: E402

bundle = Bundle(sys.argv[1])
shapes = {"Body all": {"High heels_OFF": 100.0}} if len(sys.argv) > 3 and sys.argv[3] == "flat" else None
fitter = Fitter(bundle, Profile(ROOT / "profiles" / "sample_avatar", shapes), log=lambda text: None)
for index in [int(x) for x in sys.argv[2].split(",")]:
    started = time.time()
    fitted = fitter.fit_outfit(index)
    groups = assemble.groups(fitted)
    checked = verify.run(fitted, print)
    print(f"outfit {index}: {time.time() - started:.0f} s")
    for name, worst in checked.worst.items():
        touch = checked.touching.get(name, {})
        print(f"   {name:24s} {worst['grade']:5s} worst {worst['through']:4d} / {worst['depth_mm']:4.1f} mm ({worst['pose']})"
              f"  standing: {touch.get('above', 0)} above, {touch.get('spots', 0)} touching, highest {touch.get('highest_mm', 0)} mm"
              f"  moved {checked.repaired.get(name, 0)} mm")
    for proposal in cover.plan(fitted, groups, checked.through):
        print("   shrink candidate:", proposal["label"], proposal["shape"], proposal["through"])
