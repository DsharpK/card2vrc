r"""parts v3: the whole pipeline UNATTENDED (tagger + describer, no correction by hand) into work\parts_v3\<name>_auto. Pictures only.

    python scripts\dev_parts_v3_run.py plan  sample_a sample_b sample_c      only the plan (tagger, then the describer) + plan_check.jpg
    python scripts\dev_parts_v3_run.py run   sample_a sample_b sample_c [--redo=tidy,03]
"""
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from kk2vrc import parts_gen  # noqa: E402

WORK = ROOT / "work" / "parts_v3"
TEMPLATE_FROM = ROOT / "work" / "sheet_sample_a_f"
CHARACTERS = {"sample_c": ROOT / "work" / "klein_spike" / "inputs" / "sample_c_char.png",
              "sample_a": Path(r"<REF_IMAGES>/reference_a.png"),
              "sample_b": ROOT / "refs" / "sample_b_ninja.png"}
TITLES = {"sample_c": "샘플 C (자동)", "sample_a": "샘플 A (자동)", "sample_b": "샘플 B (자동)"}


def show(folder: Path) -> None:
    data = parts_gen.read_plan(folder)
    print("  described:", data.get("described"))
    for part in parts_gen.built_parts(data):
        print(f"   {part['id']} {part['kind']:9} side={part['side']:5} length={part['length']} colour={part['colour']}  {part['words']}")
        if part.get("words_tagger") and part["words_tagger"] != part["words"]:
            print(f"        tagger: {part['words_tagger']}")
        for note in part.get("notes", []):
            if note.startswith("설명 모델"):
                print(f"        {note}")


if __name__ == "__main__":
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    names = [word for word in sys.argv[2:] if not word.startswith("--")]
    redo = [item for word in sys.argv[2:] if word.startswith("--redo=") for item in word[7:].split(",")]
    for name in names:
        started = time.time()
        folder = WORK / f"{name}_auto"
        parts_gen.prepare(folder, None, TEMPLATE_FROM)
        if sys.argv[1] == "plan":
            result = parts_gen.from_illustration(CHARACTERS[name], folder, settings, template_from=TEMPLATE_FROM, plan_only=True, redo=redo)
        else:
            result = parts_gen.from_illustration(CHARACTERS[name], folder, settings, name=f"v3_{name}", template_from=TEMPLATE_FROM, redo=redo)
            for key, value in result.items():
                print(f"  {key}: {value}")
        show(folder)
        print(f"== {name}: {(time.time() - started) / 60:.1f} min", flush=True)
