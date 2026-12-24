r"""parts v2: does a change of "side" / "length" / "colour" get applied on the next run WITHOUT drawing, and does a
change of "words" draw only that part again? On a copy of work\parts_v2\sample_c (work\parts_v2\_dry\sample_c_rerun).

    python scripts\dev_parts_v2_rerun.py keys      the three keys changed -> from_illustration; counts the pictures ComfyUI drew (must be 0)
    python scripts\dev_parts_v2_rerun.py words     words of part 05 changed -> from_illustration; only 05 may be drawn
    python scripts\dev_parts_v2_rerun.py sleeve    jacket 02 "length": "elbow" on the copy (no drawing): the sleeves cut, the body not
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from kk2vrc import parts_gen  # noqa: E402
from dev_parts_v2_run import CHARACTERS, TEMPLATE_FROM, WORK  # noqa: E402  (it also makes stdout UTF-8)

COPY = WORK / "_dry" / "sample_c_rerun"
COMFY_LOG = WORK / "comfyui.err.log"


def drawn() -> int:
    return COMFY_LOG.read_text(encoding="utf-8", errors="replace").count("got prompt")


def change(changes: dict) -> None:
    data = parts_gen.read_plan(COPY)
    for part in data["parts"]:
        part.update(changes.get(part["id"], {}))
    parts_gen.write_plan(COPY, data)


def run() -> None:
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    before = drawn()
    lines = []
    parts_gen.from_illustration(CHARACTERS["sample_c"], COPY, settings, name="rerun", template_from=TEMPLATE_FROM, log=lines.append)
    for line in lines:
        if any(word in line for word in ("맞춤", "그립니다", "다시", "seed")):
            print("  ", line[:230])
    print("pictures drawn by ComfyUI in this run:", drawn() - before)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "keys":
        if COPY.exists():
            shutil.rmtree(COPY)
        shutil.copytree(WORK / "sample_c", COPY)
        change({"04": {"length": "forearm"}, "06": {"colour": "#7a5c86"}, "05": {"side": "left"}, "07": {"length": "ankle"}})
        run()
        change({"04": {"length": None}, "06": {"colour": "keep"}, "05": {"side": "both"}, "07": {"length": None}})
        run()
    elif what == "words":
        change({"05": {"words": "white frilled garter rings with pale blue edges and small ribbon bows around both upper thighs"}})
        run()
    elif what == "sleeve":
        change({"02": {"length": "elbow"}})
        run()
