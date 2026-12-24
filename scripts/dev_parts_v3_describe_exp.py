r"""Experiments for the describer (stage b of work\parts_v3\NOTES.md): ways of asking, whole picture against close-ups.

    python scripts\dev_parts_v3_describe_exp.py <set> [name ...]      answers appended to work\parts_v3\describe_exp\<set>_<name>.jsonl
"""
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from kk2vrc import klein, qwen  # noqa: E402

OUT = ROOT / "work" / "parts_v3" / "describe_exp"
CHARACTERS = {"sample_c": ROOT / "work" / "klein_spike" / "inputs" / "sample_c_char.png",
              "sample_a": Path(r"<REF_IMAGES>/reference_a.png"),
              "sample_b": ROOT / "refs" / "sample_b_ninja.png"}
AUTO = ROOT / "work" / "parts_pipeline" / "final"
# close-ups as shares of the figure's box: (top, bottom); the whole width is kept (arms and scarves reach far out)
LOOKS = {"whole": (0.0, 1.0), "upper": (0.08, 0.55), "neck": (0.10, 0.38), "middle": (0.30, 0.75), "legs": (0.45, 1.0), "feet": (0.72, 1.0)}
KIND_LOOK = {"neckwear": "neck", "top": "upper", "dress": "middle", "bodysuit": "middle", "gloves": "upper", "skirt": "middle", "bottom": "middle",
             "frill": "middle", "legwear": "legs", "footwear": "feet", "accessory": "whole", "other": "whole"}


def looks(path) -> dict:
    picture = Image.open(path)
    mask = klein.figure_mask(picture)
    rows, columns = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
    top, bottom, left, right = int(rows[0]), int(rows[-1]), int(columns[0]), int(columns[-1])
    flat = klein.flat(picture)
    out = {}
    for name, (y0, y1) in LOOKS.items():
        box = (max(left - 8, 0), max(int(top + (bottom - top) * y0) - 8, 0), min(right + 8, flat.width), min(int(top + (bottom - top) * y1) + 8, flat.height))
        crop = flat.crop(box)
        if name != "whole":      # cut the empty sides of a close-up away
            part = mask[box[1]:box[3], box[0]:box[2]]
            cols = np.nonzero(part.any(axis=0))[0]
            if len(cols):
                crop = crop.crop((max(int(cols[0]) - 8, 0), 0, min(int(cols[-1]) + 8, crop.width), crop.height))
        out[name] = qwen.fit(crop)
    return out


def plan_parts(name: str) -> list[dict]:
    data = json.loads((AUTO / name / "parts_plan.auto.json").read_text(encoding="utf-8"))
    return [part for part in data["parts"] if part.get("build") and part.get("use", True)]


def sets(name: str) -> dict:
    parts = plan_parts(name)
    one = ("Describe only the {short} this character wears, in one line: colours, how far it reaches, material, trims and details. "
           "Only what the picture shows. If there is no {short} in the picture answer: none.")
    return {
        "open": [("whole", "List every piece of clothing this character wears from neck to feet, one per line, as: garment: colours; details. "
                           "Only what the picture shows; no hair, no face.", 300)],
        "part_whole": [("whole", one.format(short=part["short"]), 90) for part in parts],
        "part_crop": [(KIND_LOOK.get(part["kind"], "whole"), one.format(short=part["short"]), 90) for part in parts],
        "sides": [("legs", "Look at the two legs. Are both legs dressed the same (same sock or stocking, same length, same straps)? "
                           "Answer in this form:\nsame: yes or no\nleg on the left of the picture: what it wears, and how high it reaches (ankle, calf, knee or thigh)\n"
                           "leg on the right of the picture: what it wears, and how high it reaches", 120),
                  ("upper", "Look at the two arms. Are both arms dressed the same (sleeves, gloves, bandages, bands)? "
                            "Answer in this form:\nsame: yes or no\narm on the left of the picture: what it wears\narm on the right of the picture: what it wears", 120),
                  ("legs", "Is there a strap, rope, band or garter ring around a thigh? Answer in this form:\nthigh on the left of the picture: what, or nothing\n"
                           "thigh on the right of the picture: what, or nothing", 90)],
        "probes": [("neck", "Is there a ribbon, bow or tie at the neck or collar of this character (not in the hair)? Answer: yes or no, then its colour and shape in a few words.", 60),
                   ("neck", "Is there a choker or collar band around the neck? Answer: yes or no, then its colour and details in a few words.", 60),
                   ("middle", "Is there a belt, sash or bow at the waist or under the bust? Answer: yes or no, then its colour and details in a few words.", 60),
                   ("upper", "Do the sleeves end in cuffs of another colour? Answer: yes or no, then the colour of the sleeves and of the cuffs. If there are no sleeves answer: no sleeves.", 60),
                   ("upper", "Does the top or jacket have a collar of another colour? Answer: yes or no, then the kind of collar and its colour.", 60),
                   ("upper", "How far do the gloves reach: wrist, forearm, elbow or upper arm? Answer with one of these words, or: no gloves.", 20),
                   ("legs", "How high do the socks or stockings reach: ankle, calf, knee or thigh? And what colour are they, are they see-through? Answer in one line. If the legs are bare answer: none.", 60),
                   ("feet", "Describe only the shoes or boots in one line: colours, height (shoe, ankle boot, calf boot, knee boot), heel, trims.", 80)],
    }


if __name__ == "__main__":
    which = sys.argv[1].split(",")
    names = sys.argv[2:] or list(CHARACTERS)
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    with qwen.Describer(settings["sheet_generator"], log_file=ROOT / "work" / "parts_v3" / "qwen_worker.log") as model:
        print("loaded in", model.loaded_in)
        for name in names:
            pictures = looks(CHARACTERS[name])
            for look, picture in pictures.items():
                picture.save(OUT / f"_look_{name}_{look}.jpg", quality=90)
            for chosen in which:
                print(f"==== {name} / {chosen}")
                for look, question, limit in sets(name)[chosen]:
                    started = time.time()
                    answer = model.ask(pictures[look], question, max_tokens=limit)
                    seconds = round(time.time() - started, 1)
                    print(f"[{look}] {question[:110]}...\n   -> {answer}   ({seconds}s)")
                    with open(OUT / f"{chosen}_{name}.jsonl", "a", encoding="utf-8") as file:
                        file.write(json.dumps({"look": look, "question": question, "answer": answer, "seconds": seconds, "tokens": model.last["tokens"]}, ensure_ascii=False) + "\n")
