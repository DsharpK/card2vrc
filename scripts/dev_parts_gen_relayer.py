r"""Layers and package again from the part pictures there are (no drawing): python scripts\dev_parts_gen_relayer.py sample_c sheet
For sample_c the gloves' layer number is first set to 4 in the plan and parts.json (under the jacket; see parts_gen._GARMENTS)."""
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from kk2vrc import parts_gen  # noqa: E402

WORK = ROOT / "work" / "parts_pipeline"
for name in sys.argv[1:]:
    folder = WORK / "final" / name
    if name == "sample_c":
        for path, key in ((folder / "parts_plan.json", "parts"), (folder / "parts" / "parts.json", "parts")):
            data = json.loads(path.read_text(encoding="utf-8"))
            for part in data[key]:
                if part["id"] == "04":
                    part["layer"] = 4
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    result = parts_gen._finish_and_build(folder, WORK / "out", f"final_{name}", True, print)
    print(result)
