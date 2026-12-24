"""Tags of the three test characters, whole and per closer look (kept in work\\parts_pipeline\\tags_<name>.json)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kk2vrc import settings as settings_module, sheet_gen, sheet_learn  # noqa: E402

WHO = {"sample_c": ROOT / "work/klein_spike/inputs/sample_c_char.png", "sample_a": Path("<REF_IMAGES>/reference_a.png"),
       "sample_b": ROOT / "refs/sample_b_ninja.png"}
settings = settings_module.load()
for name, path in WHO.items():
    out = ROOT / "work/parts_pipeline" / f"tags_{name}.json"
    if out.exists():
        found = json.loads(out.read_text(encoding="utf-8"))
        if "colour_scores" not in found:
            from kk2vrc import parts_gen
            found["colour_scores"] = parts_gen.colour_scores(path, settings)
            out.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
        continue
    whole = sheet_gen.tags(path, settings)
    low = sheet_gen.tags(path, settings, threshold=0.2)
    looks = sheet_learn.details(path, "", settings)
    out.write_text(json.dumps({"whole": whole, "low": low, "looks": looks}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(name, "whole:", whole)
    for look, found in looks.items():
        print("   ", look, ":", [t for t in found if t not in whole])
    print("    low only:", [t for t in low if t not in whole])
