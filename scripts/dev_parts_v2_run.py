r"""parts v2 (side / length / colour keys, sheet path placed by a turnaround): the runs into work\parts_v2\<name>.

    python scripts\dev_parts_v2_run.py run sample_a sample_b sample_c sheet [--redo=tidy,03]    pictures only (no Unity build)
    python scripts\dev_parts_v2_run.py fit sample_a ...                                    only fit_parts + pictures again (after changing keys in the plan)
    python scripts\dev_parts_v2_run.py plans                                            (re)write the v2 plans from work\parts_pipeline\final\<name>

The plans start as copies of work\parts_pipeline\final\<name>\parts_plan.json (tagger + one human pass over the
words) and get the changes of V2 below: what a person sets after a look at the illustration.
"""
import io
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from kk2vrc import parts_gen  # noqa: E402

WORK = ROOT / "work" / "parts_v2"
FINAL = ROOT / "work" / "parts_pipeline" / "final"
TEMPLATE_FROM = ROOT / "work" / "sheet_sample_a_f"
CHARACTERS = {"sample_c": ROOT / "work" / "klein_spike" / "inputs" / "sample_c_char.png",
              "sample_a": Path(r"<REF_IMAGES>/reference_a.png"),
              "sample_b": ROOT / "refs" / "sample_b_ninja.png"}
READY_SHEET = Path(r"<REF_IMAGES>/reference_breakdown.jpg")
READY_PARTS = ROOT / "work" / "parts_dev" / "sample_c" / "parts"
# {name: {part id: changes}}; an id the plan does not have is a part added by hand. Left and right are the wearer's.
V2 = {
    "sample_a": {     # illustration: thigh-high on her left leg, knee sock + crossed straps on her right; scarf black outside, teal inside, purple ends
        "01": {"colour": "auto"},
        "04": {"words": "black patterned thigh-high stocking with a fishnet band at the top", "short": "stocking", "name_ko": "검은 니삭스 (왼쪽)",
               "side": "left"},
        "09": {"kind": "legwear", "words": "black patterned knee-high sock with a fishnet band at the top", "short": "knee sock", "name_ko": "검은 무릎 양말 (오른쪽)",
               "slug": "knee_sock", "layer": 2, "side": "right", "length": "knee", "build": True, "use": True, "check": False, "notes": [], "tags": []},
        "10": {"kind": "accessory", "words": "thin black straps wrapped twice around the thigh", "short": "thigh straps", "name_ko": "허벅지 끈 (오른쪽)",
               "slug": "thigh_strap", "layer": 6, "side": "right", "build": True, "use": True, "check": False, "notes": [], "tags": []},
    },
    "sample_b": {     # illustration: bandage on her right upper arm down to the elbow, rope on her right thigh, navy socks to just under the knee
        "05": {"words": "white bandages wrapped around the upper arm", "side": "right", "length": "elbow", "name_ko": "팔 붕대 (오른쪽)"},
        "06": {"side": "right", "name_ko": "허벅지 끈 (오른쪽)"},
        "07": {"length": "knee"},
    },
    "sample_c": {    # illustration: gloves end at the wrist, stockings are grey (drawn near black)
        "04": {"length": "wrist"},
        "06": {"colour": "auto"},
    },
    # the ready-made sheet: the plan is written from the sheet (plan_from_sheet), then these words (the same a person gave the
    # illustration of this character) and keys
    "sheet": {
        "01": {"words": "periwinkle blue cropped long-sleeved bolero jacket with a large white sailor collar and wide white turned-up cuffs", "short": "jacket"},
        "02": {"words": "black high-leg halter-neck one-piece swimsuit", "short": "swimsuit"},
        "03": {"words": "white frilled garter rings with pale blue edges around both upper thighs", "short": "frilled garters"},
        "04": {"words": "teal green sailor neckerchief with a small gold star clasp", "short": "neckerchief"},
        "05": {"words": "short black gloves", "short": "gloves", "length": "wrist"},
        "06": {"words": "sheer dark grey thigh-high stockings with thin black garter straps", "short": "stockings", "colour": "auto"},
        "07": {"words": "blue-grey high-heeled ankle boots with folded cuffs and a buckled strap", "short": "boots"},
    },
}


def changed(data: dict, name: str) -> dict:
    by_id = {part["id"]: part for part in data["parts"]}
    for part, change in V2[name].items():
        if part in by_id:
            by_id[part].update(change)
        else:
            data["parts"].append({"id": part, **change})
    return data


def plans(names) -> None:
    for name in names:
        folder = WORK / name
        parts_gen.prepare(folder, None, TEMPLATE_FROM)
        if name == "sheet":
            if not (folder / "parts" / "parts.json").is_file():
                shutil.copytree(READY_PARTS, folder / "parts")
            (folder / parts_gen.PLAN_FILE).unlink(missing_ok=True)
            parts_gen.plan_from_sheet(folder)
            shutil.copy(folder / parts_gen.PLAN_FILE, folder / "parts_plan.auto.json")
        else:
            for file in ("parts_plan.json", "parts_tags.json"):
                shutil.copy(FINAL / name / file, folder / file)
            shutil.copy(FINAL / name / "parts_plan.json", folder / "parts_plan.final.json")
        data = changed(parts_gen.read_plan(folder), name)
        parts_gen.write_plan(folder, data)
        print(name, "plan:")
        for part in parts_gen.built_parts(parts_gen.read_plan(folder)):
            print(f"   {part['id']} {part['kind']:9} side={part['side']:5} length={part['length']} colour={part['colour']}  {part['words']}")


def run(names, redo=()) -> None:
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    for name in names:
        started = time.time()
        folder = WORK / name
        if not (folder / parts_gen.PLAN_FILE).is_file():
            plans([name])
        if name == "sheet":
            result = parts_gen.from_sheet(READY_SHEET, folder, settings, name="v2_sheet", template_from=TEMPLATE_FROM, parts_from=READY_PARTS, redo=redo)
        else:
            result = parts_gen.from_illustration(CHARACTERS[name], folder, settings, name=f"v2_{name}", template_from=TEMPLATE_FROM, redo=redo)
        for key, value in result.items():
            print(f"  {key}: {value}")
        print(f"== {name}: {(time.time() - started) / 60:.1f} min", flush=True)


def fit(names) -> None:
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    for name in names:
        folder = WORK / name
        report = parts_gen.fit_parts(folder, None if name == "sheet" else CHARACTERS[name], settings, pictures=name != "sheet")
        print(json.dumps({part: {key: value for key, value in found.items() if key != "notes"} for part, found in report.items()}, ensure_ascii=False, indent=1))
        parts_gen.turnaround_sides(folder)
        parts_gen._finish_and_build(folder, None, f"v2_{name}", False, print)


if __name__ == "__main__":
    words = [word for word in sys.argv[2:] if not word.startswith("--")]
    again = [item for word in sys.argv[2:] if word.startswith("--redo=") for item in word[7:].split(",")]
    {"plans": lambda: plans(words or list(V2)), "run": lambda: run(words, again), "fit": lambda: fit(words)}[sys.argv[1]]()
