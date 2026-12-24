r"""Describer experiments, round 3: choices by letter (also for left/right, asked twice in another order), colour words, one plain sentence
with the answer's first words given.

    python scripts\dev_parts_v3_describe_exp3.py [name ...]
"""
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kk2vrc import qwen  # noqa: E402
from dev_parts_v3_describe_exp2 import CHARACTERS, KIND_LOOK, OUT, looks, plan_parts  # noqa: E402

LIMB = {"gloves": "arm", "legwear": "leg", "footwear": "leg"}


def limb_of(part) -> str | None:
    text = part["words"] + " " + part["short"]
    if part["kind"] in LIMB:
        return LIMB[part["kind"]]
    if "thigh" in text or "leg" in text:
        return "leg"
    if "arm" in text or "wrist" in text:
        return "arm"
    return None


def questions(name: str) -> list:
    out = []
    for part in plan_parts(name):
        look, short = KIND_LOOK.get(part["kind"], "whole"), part["short"]
        limb = limb_of(part)
        if limb:
            look = "legs" if limb == "leg" else "upper"
        out.append((look, f"colour {short}", f"What colour is the {short} of this character? Answer with one or two colour words only.", 8, None))
        out.append((look, f"sentence {short}", f"Describe the {short} of this character in one short sentence. Only what is clearly visible in the picture.", 45, f"The {short}"))
        if limb:
            where = "thigh" if "thigh" in part["words"] else limb
            for order in (("A: on both {w}s", "B: only on the {w} at the left side of the picture", "C: only on the {w} at the right side of the picture"),
                          ("A: only on the {w} at the right side of the picture", "B: only on the {w} at the left side of the picture", "C: on both {w}s")):
                out.append((look, f"side {short}", f"Look at the {short}. Where is it worn? Write one letter.\n" + "\n".join(order).format(w=where), 6, None))
        if part["kind"] == "legwear":
            out.append((look, "legs alike", "Compare the legwear on the two legs. Write one letter.\nA: the same on both legs, same length\n"
                                            "B: longer on the leg at the left side of the picture\nC: longer on the leg at the right side of the picture", 6, None))
            out.append((look, f"length {short}", f"How high does the {short} reach at its longest? Write one letter.\nA: to the ankle\nB: to the middle of the calf\n"
                                                 "C: to just under the knee\nD: over the knee, onto the thigh", 6, None))
            out.append((look, f"sheer {short}", f"What is the {short} like? Write one letter.\nA: opaque cloth\nB: thin see-through cloth, the skin shows through\nC: fishnet", 6, None))
        if part["kind"] in ("top", "dress"):
            out.append(("upper", f"collar {short}", f"What kind of collar does the {short} have? Write one letter.\nA: no collar\nB: a small collar of the same colour\n"
                                                    "C: a collar of another colour\nD: a large sailor collar of another colour", 6, None))
            out.append(("upper", "collar colour", f"What colour is the collar of the {short}? Answer with one or two colour words, or: no collar.", 8, None))
            out.append(("upper", "cuff colour", f"What colour are the cuffs at the end of the sleeves of the {short}? Answer with one or two colour words, or: no sleeves.", 8, None))
    out += [("neck", "ribbon colour", "What colour is the ribbon bow at the neck? Answer with one or two colour words, or: no ribbon.", 8, None),
            ("neck", "choker", "What is on the choker band around the neck? Write one letter.\nA: there is no choker band\nB: a plain band\nC: a band with a buckle\nD: a band with a bell or pendant", 6, None),
            ("upper", "sash", "Is a cloth sash or ribbon tied around the body under the bust or at the waist? Write one letter.\nA: no\nB: yes, tied in a bow in front\nC: yes, a wide obi sash", 6, None),
            ("upper", "sash colour", "What colour is the sash or ribbon tied around the body under the bust? Answer with a few words, or: no sash.", 12, None)]
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or list(CHARACTERS)
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    with qwen.Describer(settings["sheet_generator"], log_file=ROOT / "work" / "parts_v3" / "qwen_worker.log") as model:
        for name in names:
            pictures = looks(CHARACTERS[name])
            print(f"==== {name}")
            for look, label, question, limit, first in questions(name):
                started = time.time()
                if first:
                    answer = first + " " + model.ask(pictures[look], qwen.chat(question) + first, max_tokens=limit, raw=True)
                else:
                    answer = model.ask(pictures[look], question, max_tokens=limit)
                seconds = round(time.time() - started, 1)
                shown = question.replace("\n", " | ")
                print(f"[{look}] {label}: {shown[:160]}\n   -> {answer}   ({seconds}s)")
                with open(OUT / f"r3_{name}.jsonl", "a", encoding="utf-8") as file:
                    file.write(json.dumps({"look": look, "label": label, "question": question, "answer": answer, "seconds": seconds}, ensure_ascii=False) + "\n")
