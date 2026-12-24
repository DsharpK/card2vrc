r"""parts v3: the describer's safety rules, checked WITHOUT the model (a stand-in answers). No GPU.

    python scripts\dev_parts_v3_test.py

1. unknown keys of the plan and of a part survive describe(); words_tagger is kept; notes say what came from the describer
2. model file missing -> the plan on disk is not touched
3. the describer fails halfway -> the plan on disk is not touched
4. answers that cannot be read ("I cannot tell") -> no words, side, length or colour change
5. "describe": false, or a plan that was described already -> not asked again
"""
import io
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from kk2vrc import parts_gen, qwen  # noqa: E402

WORK = ROOT / "work" / "parts_v3"
SOURCE = WORK / "plan_run1" / "sample_b" / "parts_plan.tagger.json"       # the tagger's plan of Sample B
PICTURE = ROOT / "refs" / "sample_b_ninja.png"
SETTINGS = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
asked = []


def stand_in(answer):
    class Model:
        loaded_in = 0.0

        def __init__(self, options, log=print, **more):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def ask(self, picture, question, **more):
            asked.append(question)
            return answer(question)
    return Model


def fresh(name: str, **top) -> Path:
    folder = WORK / "_test" / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    data.pop("described", None)
    data.update(top)
    data["my_note"] = {"kept": True}
    data["parts"][0]["my_key"] = [1, 2, 3]
    (folder / parts_gen.PLAN_FILE).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return folder


def good(question: str) -> str:
    """Answers as the real model gave them for Sample B, by the text of the choice (so every order agrees)."""
    def letter(wanted: str) -> str:
        return next((line[0] for line in question.splitlines() if line[1:3] == ": " and wanted in line), "A")
    if "Where is it worn" in question:
        return letter("left side of the picture") if "strap" in question else letter("on both")
    if "How high" in question:
        return letter("just under the knee")
    if "What are the" in question and "like?" in question:
        return letter("opaque")
    if "Which of these does the character wear at the neck" in question:
        return ", ".join(line[0] for line in question.splitlines() if "choker band" in line or "ribbon bow" in line)
    if "What is on the choker band" in question:
        return letter("a buckle")
    if "ribbon bow at the neck" in question:
        return "Red"
    if "one short sentence" in question:
        return "are white with brown accents."
    if "What colour" in question:
        return "White." if "bandage" in question else "Black" if "sock" in question or "collar" in question else "Red and white"
    return "?"


def check(name: str, wanted: bool, what: str) -> None:
    print(("ok   " if wanted else "FAIL ") + name + ": " + what)
    if not wanted:
        failures.append(name)


failures = []
real = qwen.Describer, qwen.available
log = lambda text: None  # noqa: E731

# 1
qwen.Describer, qwen.available = stand_in(good), lambda options: True
folder = fresh("keys", describe=True)
parts_gen.make_plan(PICTURE, folder, SETTINGS, log=log)
data = json.loads((folder / parts_gen.PLAN_FILE).read_text(encoding="utf-8"))
by = {part["id"]: part for part in data["parts"]}
check("1 unknown keys", data.get("my_note") == {"kept": True} and data["parts"][0].get("my_key") == [1, 2, 3], "top-level and part keys kept")
check("1 words_tagger", by["01"]["words_tagger"] == "black collar" and by["01"]["words"] == "black choker with a buckle", by["01"]["words"])
check("1 side", by["06"].get("side") == "right" and by["05"].get("side", "both") == "both", f"rope {by['06'].get('side')}, bandages {by['05'].get('side', 'both')}")
check("1 length", by["07"].get("length") == "knee", f"socks {by['07'].get('length')}")
check("1 colour put in", by["05"]["words"] == "white arm bandages", by["05"]["words"])
check("1 shoes", by["08"]["words"] == "white knee-high boots with brown accents", by["08"]["words"])
added = [part for part in data["parts"] if part.get("slug") == "neck_ribbon"]
check("1 part added", len(added) == 1 and added[0]["check"] is True and added[0]["words"] == "red ribbon bow at the neck", str(added[0]["words"] if added else None))
check("1 notes", all(any(note.startswith("설명 모델:") for note in by[key].get("notes", [])) for key in ("01", "05", "06", "07", "08")), "every change has its note")
check("1 stamp and files", "described" in data and (folder / "parts_plan.tagger.json").is_file() and (folder / parts_gen.DESCRIBE_FILE).is_file(), str(data.get("described")))
check("1 readable", len(parts_gen.built_parts(parts_gen.read_plan(folder))) == 8, "read_plan takes the described plan")
# 5b: described already -> not again
asked.clear()
parts_gen.make_plan(PICTURE, folder, SETTINGS, log=log)
check("5 described already", not asked, "no questions")

# 2
qwen.Describer, qwen.available = real
folder = fresh("missing", describe=True)
before = (folder / parts_gen.PLAN_FILE).read_bytes()
missing = json.loads(json.dumps(SETTINGS))
missing["sheet_generator"]["describer_model"] = "not_there.safetensors"
parts_gen.make_plan(PICTURE, folder, missing, log=log)
check("2 model missing", (folder / parts_gen.PLAN_FILE).read_bytes() == before, "plan untouched")

# 3
def broken(question: str) -> str:
    if len(asked) > 5:
        raise RuntimeError("the worker died")
    return good(question)


asked.clear()
qwen.Describer, qwen.available = stand_in(broken), lambda options: True
folder = fresh("broken", describe=True)
before = (folder / parts_gen.PLAN_FILE).read_bytes()
said = []
parts_gen.make_plan(PICTURE, folder, SETTINGS, log=said.append)
check("3 describer fails", (folder / parts_gen.PLAN_FILE).read_bytes() == before and any("실패" in text for text in said), "plan untouched, failure logged")

# 4
qwen.Describer = stand_in(lambda question: "I cannot tell from the picture.")
folder = fresh("unreadable", describe=True)
parts_gen.make_plan(PICTURE, folder, SETTINGS, log=log)
data = json.loads((folder / parts_gen.PLAN_FILE).read_text(encoding="utf-8"))
same = all(part["words"] == part.get("words_tagger", part["words"]) and part.get("side", "both") == "both" and not part.get("length")
           and part.get("colour", "keep") == "keep" for part in data["parts"])
check("4 unreadable answers", same and data["described"]["changed"] == [] and len(data["parts"]) == len(json.loads(SOURCE.read_text(encoding="utf-8"))["parts"]),
      "nothing changed, nothing added")

# 5
asked.clear()
qwen.Describer = stand_in(good)
folder = fresh("off", describe=False)
before = (folder / parts_gen.PLAN_FILE).read_bytes()
parts_gen.make_plan(PICTURE, folder, SETTINGS, log=log)
check("5 describe false", not asked and (folder / parts_gen.PLAN_FILE).read_bytes() == before, "not asked, untouched")

qwen.Describer, qwen.available = real
print("\nall passed" if not failures else f"\nFAILED: {failures}")
sys.exit(1 if failures else 0)
