r"""Describer experiments, round 4: left/right by letter in three orders (a side counts only when all three agree), and how often
the choice questions that are to be built in agree with themselves."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kk2vrc import qwen  # noqa: E402
from dev_parts_v3_describe_exp2 import CHARACTERS, OUT, looks, plan_parts  # noqa: E402
from dev_parts_v3_describe_exp3 import limb_of  # noqa: E402

CHOICES = {"both": "on both {w}s", "left": "only on the {w} at the left side of the picture", "right": "only on the {w} at the right side of the picture"}
ORDERS = (("both", "left", "right"), ("right", "left", "both"), ("left", "both", "right"))


def ask_choice(model, picture, lead: str, choices: dict, orders) -> list:
    out = []
    for order in orders:
        text = lead + " Write one letter.\n" + "\n".join(f"{letter}: {choices[key]}" for letter, key in zip("ABCDE", order))
        answer = model.ask(picture, text, max_tokens=4).strip()[:1].upper()
        out.append(order["ABCDE".index(answer)] if answer in "ABCDE"[:len(order)] and answer else "?")
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or list(CHARACTERS)
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    with qwen.Describer(settings["sheet_generator"], log_file=ROOT / "work" / "parts_v3" / "qwen_worker.log") as model:
        for name in names:
            pictures = looks(CHARACTERS[name])
            print(f"==== {name}")
            for part in plan_parts(name):
                limb = limb_of(part) if part["kind"] != "bodysuit" else None
                if not limb:
                    continue
                where = "thigh" if "thigh strap" in part["words"] or part["kind"] == "frill" else limb
                look = "legs" if limb == "leg" else "upper"
                for view in (look, "whole"):
                    found = ask_choice(model, pictures[view], f"Look at the {part['short']}. Where is it worn?", {k: v.format(w=where) for k, v in CHOICES.items()}, ORDERS)
                    print(f"  side of {part['short']} [{view}]: {found}")
                    with open(OUT / f"r4_{name}.jsonl", "a", encoding="utf-8") as file:
                        file.write(json.dumps({"part": part["short"], "look": view, "sides": found}) + "\n")
            alike = {"same": "the same on both legs, same length", "left": "longer on the leg at the left side of the picture", "right": "longer on the leg at the right side of the picture"}
            for view in ("legs", "whole"):
                print(f"  legs alike [{view}]:", ask_choice(model, pictures[view], "Compare the socks or stockings on the two legs.", alike, (("same", "left", "right"), ("right", "left", "same"), ("left", "same", "right"))))
            sheer = {"opaque": "opaque cloth", "sheer": "thin see-through cloth, the skin shows through", "fishnet": "fishnet"}
            for part in plan_parts(name):
                if part["kind"] == "legwear":
                    print(f"  sheer {part['short']}:", ask_choice(model, pictures["legs"], f"What is the {part['short']} like?", sheer, (("opaque", "sheer", "fishnet"), ("fishnet", "opaque", "sheer"), ("sheer", "fishnet", "opaque"))))
                    lengths = {"ankle": "to the ankle", "calf": "to the middle of the calf", "knee": "to just under the knee", "thigh": "over the knee, onto the thigh"}
                    print(f"  length {part['short']}:", ask_choice(model, pictures["legs"], f"How high does the {part['short']} reach at its longest?", lengths, (("ankle", "calf", "knee", "thigh"), ("thigh", "knee", "calf", "ankle"), ("knee", "ankle", "thigh", "calf"))))
                if part["kind"] == "gloves" and "glove" in part["words"]:
                    lengths = {"none": "there are no gloves", "wrist": "they end at the wrist", "forearm": "they cover half of the forearm", "elbow": "they reach the elbow", "upper arm": "they reach above the elbow"}
                    print(f"  length {part['short']}:", ask_choice(model, pictures["upper"], "How far up the arm do the gloves reach?", lengths, (("none", "wrist", "forearm", "elbow", "upper arm"), ("upper arm", "elbow", "forearm", "wrist", "none"), ("forearm", "none", "elbow", "wrist", "upper arm"))))
            neck = {"scarf": "a scarf", "neckerchief": "a neckerchief", "choker": "a choker band", "ribbon": "a ribbon bow", "none": "none of these"}
            for key in ("choker", "ribbon"):
                yes = {"yes": f"yes, {neck[key]} is clearly there", "no": f"no, there is no {neck[key][2:]}"}
                print(f"  neck {key}:", ask_choice(model, pictures["neck"], f"Does the character wear {neck[key]} at the neck (not in the hair)?", yes, (("yes", "no"), ("no", "yes"))))
            ends = {"none": "there are no sleeves", "plain": "plain, the same colour as the sleeve", "cuffs": "cuffs of another colour", "frills": "frills"}
            print("  sleeve ends:", ask_choice(model, pictures["upper"], "What are the ends of the sleeves like?", ends, (("none", "plain", "cuffs", "frills"), ("frills", "cuffs", "plain", "none"), ("cuffs", "none", "frills", "plain"))))
            sash = {"no": "no", "bow": "yes, tied in a bow in front", "obi": "yes, a wide obi sash"}
            print("  sash:", ask_choice(model, pictures["upper"], "Is a cloth sash or ribbon tied around the body under the bust or at the waist?", sash, (("no", "bow", "obi"), ("obi", "no", "bow"), ("bow", "obi", "no"))))
