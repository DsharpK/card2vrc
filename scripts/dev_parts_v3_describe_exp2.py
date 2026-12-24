r"""Describer experiments, round 2: short phrases, correcting the tagger's draft, choices by letter, one limb per close-up.

    python scripts\dev_parts_v3_describe_exp2.py <set,set> [name ...]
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
LOOKS = {"whole": (0.0, 1.0), "upper": (0.08, 0.55), "neck": (0.10, 0.38), "middle": (0.30, 0.75), "legs": (0.45, 1.0), "feet": (0.72, 1.0)}
KIND_LOOK = {"neckwear": "neck", "top": "upper", "dress": "middle", "bodysuit": "middle", "gloves": "upper", "skirt": "middle", "bottom": "middle",
             "frill": "middle", "legwear": "legs", "footwear": "feet", "accessory": "whole", "other": "whole"}


def looks(path) -> dict:
    """Close-ups of the figure on white (also when the illustration has a painted flat background)."""
    picture = Image.open(path)
    mask = klein.figure_mask(picture)
    flat = np.asarray(klein.flat(picture)).copy()
    flat[~mask] = 255
    flat = Image.fromarray(flat)
    rows, columns = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
    top, bottom, left, right = int(rows[0]), int(rows[-1]), int(columns[0]), int(columns[-1])
    tall = bottom - top
    out = {}

    def cut(y0, y1, x0=left, x1=right, tight=True):
        box = (max(int(x0) - 8, 0), max(int(top + tall * y0) - 8, 0), min(int(x1) + 8, flat.width), min(int(top + tall * y1) + 8, flat.height))
        crop = flat.crop(box)
        if tight:
            cols = np.nonzero(mask[box[1]:box[3], box[0]:box[2]].any(axis=0))[0]
            if len(cols):
                crop = crop.crop((max(int(cols[0]) - 8, 0), 0, min(int(cols[-1]) + 8, crop.width), crop.height))
        return qwen.fit(crop)

    for name, (y0, y1) in LOOKS.items():
        out[name] = cut(y0, y1, tight=name != "whole")
    # the middle of the body: the middle of the figure's widest run of pixels at chest height
    centre = []
    for y in range(int(top + tall * 0.2), int(top + tall * 0.42)):
        run = _runs(mask[y])
        if run:
            a, b = max(run, key=lambda r: r[1] - r[0])
            centre.append((a + b) / 2)
    centre = float(np.median(centre))
    # the gap between the legs: of the gaps in a row of the lower legs, the one nearest the body's middle
    gaps = []
    for y in range(int(top + tall * 0.62), int(top + tall * 0.95)):
        run = [r for r in _runs(mask[y]) if r[1] - r[0] > tall * 0.02]
        between = [((a[1] + b[0]) / 2) for a, b in zip(run, run[1:])]
        if between:
            gaps.append(min(between, key=lambda x: abs(x - centre)))
    out["_centre"], out["_split"] = centre, None
    if len(gaps) > 0.25 * tall * 0.33:
        split = float(np.median(gaps))
        out["_split"] = split
        wide = tall * 0.2
        out["leg_left"] = cut(0.42, 1.0, split - wide, split, tight=False)        # left and right OF THE PICTURE
        out["leg_right"] = cut(0.42, 1.0, split, split + wide, tight=False)
    wide = tall * 0.33
    out["arm_left"] = cut(0.10, 0.60, centre - wide, centre, tight=False)
    out["arm_right"] = cut(0.10, 0.60, centre, centre + wide, tight=False)
    return out


def _runs(row) -> list:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def plan_parts(name: str) -> list[dict]:
    data = json.loads((AUTO / name / "parts_plan.auto.json").read_text(encoding="utf-8"))
    return [part for part in data["parts"] if part.get("build") and part.get("use", True)]


LEG = ("This close-up shows ONE leg of a character. Answer in exactly this form, nothing else:\n"
       "legwear: none / ankle sock / calf-high sock / knee-high sock / thigh-high stocking / pantyhose\n"
       "legwear colour: ...\n"
       "around the thigh: nothing / strap / rope / garter ring / frill\n"
       "shoe: ...")
ARM = ("This close-up shows ONE arm of a character and half of her chest. What is on the arm, from the shoulder down to the fingers? "
       "Answer in exactly this form, nothing else:\n"
       "upper arm: bare skin / sleeve / bandage / arm band\n"
       "forearm: bare skin / sleeve / bandage / glove\n"
       "hand: bare / glove / hidden\n"
       "colours: ...")


def sets(name: str) -> dict:
    parts = plan_parts(name)
    phrase = ("Look only at the {short} of this character. Write one short phrase for it, like a label in a shop: its main colour, the kind of garment, "
              "then only the features you can clearly see (collar, cuffs, trims, pattern, see-through parts, buckle or clasp) with their colours. "
              "No guesses, nothing about hair or other garments. Write only the phrase.")
    draft = ("A tagging program described the {short} of this character as: \"{words}\". Compare it with the picture and write the corrected description "
             "in one line of at most 25 words: correct wrong colours, add the colours of collar, cuffs, trims and clasps that you can clearly see, "
             "leave out what is not in the picture. Write only the description.")
    return {
        "phrase": [(KIND_LOOK.get(part["kind"], "whole"), phrase.format(short=part["short"]), 70) for part in parts],
        "draft": [(KIND_LOOK.get(part["kind"], "whole"), draft.format(short=part["short"], words=part["words"]), 70) for part in parts],
        "letters": [("neck", "Which of these does the character wear at the neck? Write the letters of all that are clearly there, then stop.\n"
                             "A: scarf\nB: neckerchief\nC: choker band\nD: ribbon bow\nE: necktie\nF: none of these", 20),
                    ("middle", "Which of these does the character wear at the waist? Write the letters of all that are clearly there, then stop.\n"
                               "A: belt with a buckle\nB: cloth sash tied in a bow\nC: rope\nD: corset\nE: none of these", 20),
                    ("upper", "How far up the arm do the gloves reach? Write one letter.\nA: there are no gloves\nB: they end at the wrist\n"
                              "C: they cover half of the forearm\nD: they reach the elbow\nE: they reach above the elbow", 8),
                    ("upper", "What are the ends of the sleeves like? Write one letter.\nA: there are no sleeves\nB: plain, the same colour as the sleeve\n"
                              "C: cuffs of another colour\nD: frills", 8)],
        "leg": [("leg_left", LEG, 60), ("leg_right", LEG, 60)],
        "arm": [("arm_left", ARM, 60), ("arm_right", ARM, 60)],
    }


if __name__ == "__main__":
    which = sys.argv[1].split(",")
    names = sys.argv[2:] or list(CHARACTERS)
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    with qwen.Describer(settings["sheet_generator"], log_file=ROOT / "work" / "parts_v3" / "qwen_worker.log") as model:
        for name in names:
            pictures = looks(CHARACTERS[name])
            print(f"== {name}: centre {pictures['_centre']:.0f}, split {pictures['_split']}")
            for look, picture in pictures.items():
                if not look.startswith("_"):
                    picture.save(OUT / f"_look2_{name}_{look}.jpg", quality=90)
            for chosen in which:
                print(f"==== {name} / {chosen}")
                for look, question, limit in sets(name)[chosen]:
                    if look not in pictures:
                        print(f"[{look}] no such close-up")
                        continue
                    started = time.time()
                    answer = model.ask(pictures[look], question, max_tokens=limit)
                    seconds = round(time.time() - started, 1)
                    print(f"[{look}] {question[:100]}...\n   -> {answer}   ({seconds}s)")
                    with open(OUT / f"r2_{chosen}_{name}.jsonl", "a", encoding="utf-8") as file:
                        file.write(json.dumps({"look": look, "question": question, "answer": answer, "seconds": seconds}, ensure_ascii=False) + "\n")
