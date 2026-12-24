"""Where a sheet's cloth lets skin through: per piece and pose, the body parts and heights of those places."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
from kk2vrc import sheet, verify  # noqa: E402
from kk2vrc.fit import SEGMENTS, Fitter  # noqa: E402
from kk2vrc.pipeline import ROOT, load_settings  # noqa: E402
from kk2vrc.profile import Profile  # noqa: E402

folder = Path(sys.argv[1])
settings = load_settings()
info, layers = sheet.load(folder)
profile = Profile(ROOT / "profiles" / (info.get("profile") or settings["default_profile"]))
work = Path(settings["work_dir"]) / "sheet_through"
(work / "textures").mkdir(parents=True, exist_ok=True)
bundle = sheet.SheetBundle("through", work)
fitter = Fitter.avatar_only(profile, bundle, log=lambda text: None)
fitted = sheet.build(fitter, layers, bundle, work / "textures", lambda text: None, arms_down=float(info.get("arms_down", 0.0)))
checked = verify.run(fitted, lambda text: None)
names = np.array(SEGMENTS)[fitter.av_vertex_segment]
for name, flags in checked.through.items():
    if flags.sum() < 3:
        continue
    where = np.nonzero(flags)[0]
    parts, counts = np.unique(names[where], return_counts=True)
    rest = fitter.av_positions[where] if hasattr(fitter, "av_positions") else None
    print(name, int(flags.sum()), checked.worst.get(name), dict(zip(parts.tolist(), counts.tolist())))
