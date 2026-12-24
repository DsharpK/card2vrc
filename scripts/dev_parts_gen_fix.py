r"""Repair stage experiments and the final runs of parts_gen (work\parts_pipeline).

    python scripts\dev_parts_gen_fix.py p6                 turnaround with plan words corrected by hand (2 seeds each) + tagger on turnarounds
    python scripts\dev_parts_gen_fix.py final sample_c sample_a sample_b sheet [--nobuild] [--auto] [--redo=tidy,03]
                                                           fresh folders work\parts_pipeline\final\<name>; --auto keeps the tagger's words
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

from PIL import Image  # noqa: E402

from kk2vrc import klein, parts_gen, sheet_gen  # noqa: E402

WORK = ROOT / "work" / "parts_pipeline"
TEMPLATE_FROM = ROOT / "work" / "sheet_sample_a_f"
CHARACTERS = {"sample_c": ROOT / "work" / "klein_spike" / "inputs" / "sample_c_char.png",
              "sample_a": Path(r"<REF_IMAGES>/reference_a.png"),
              "sample_b": ROOT / "refs" / "sample_b_ninja.png"}
READY_SHEET = Path(r"<REF_IMAGES>/reference_breakdown.jpg")
TITLES = {"sample_c": "샘플 C", "sample_a": "샘플 A", "sample_b": "샘플 B"}
# What a person corrects in parts_plan.json after a look at the illustration: {id: {field: value}}. An id the tagger's
# plan does not have is a part added by hand.
CORRECTED = {
    "sample_c": {
        "01": {"words": "teal green sailor neckerchief with a small gold star clasp"},
        "02": {"words": "periwinkle blue cropped long-sleeved bolero jacket with a large white sailor collar and wide white turned-up cuffs", "short": "jacket"},
        "03": {"words": "black high-leg halter-neck leotard"},
        "04": {"words": "short black wrist-length gloves", "name_ko": "검은 짧은 장갑", "layer": 4},
        "05": {"words": "white frilled garter rings with pale blue edges around both upper thighs", "short": "frilled garters", "name_ko": "허벅지 프릴", "check": False},
        "06": {"words": "sheer dark grey thigh-high stockings with thin black garter straps", "short": "stockings", "name_ko": "회색 니삭스"},
        "07": {"words": "blue-grey high-heeled ankle boots with folded cuffs and a buckled strap"},
    },
    "sample_a": {
        "01": {"words": "long black scarf wrapped around the neck, with teal lining and two very long ends that fade to purple", "name_ko": "긴 검은 스카프"},
        "02": {"words": "blue sleeveless short kimono-style dress with white flower print, white frilled neckline, see-through black chest panel, "
                        "black-and-white striped obi sash with a bow, and long pointed hem panels with pink lining"},
        "03": {"words": "see-through black mesh detached sleeves from the upper arms to the wrists with black cuffs"},
        "04": {"words": "black patterned thigh-high stockings with a fishnet band at the top and thin black thigh straps", "short": "stockings",
               "name_ko": "검은 니삭스 (좌우 같게)"},
        "05": {"words": "black split-toe shoes with thick white soles", "name_ko": "검은 신발"},
    },
    "sample_b": {
        "01": {"words": "black leather choker with a silver buckle", "short": "choker", "name_ko": "검은 초커"},
        "02": {"words": "white sleeveless cropped wrap shirt with a fishnet chest panel and a blue striped sash tied in a bow under the bust"},
        "03": {"words": "red pleated mini skirt with a white lace hem, a wide white belt with a silver buckle, and thin black suspenders"},
        "05": {"words": "white bandages wrapped around the upper arms"},
        "06": {"words": "red-and-white twisted rope tied around the thigh with small tassels", "short": "rope"},
        "07": {"words": "short navy blue socks that show just above the boots", "name_ko": "남색 짧은 양말"},
        "08": {"words": "white knee-high boots with brown and pink diamond trim and brown soles"},
        "13": {"kind": "neckwear", "words": "red striped ribbon bow at the neck", "short": "neck ribbon", "name_ko": "빨간 목 리본", "slug": "neck_ribbon",
               "layer": 6, "build": True, "use": True, "check": False, "notes": [], "tags": []},
    },
}


def corrected(data: dict, name: str) -> dict:
    by_id = {part["id"]: part for part in data["parts"]}
    for part, change in CORRECTED[name].items():
        if part in by_id:
            by_id[part].update(change)
        else:
            data["parts"].append({"id": part, **change})
    data["title"] = TITLES[name]
    return data


def p6(seeds=(1, 2)) -> None:
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    out = WORK / "exp" / "p6"
    out.mkdir(parents=True, exist_ok=True)
    for name in CHARACTERS:
        folder = WORK / name
        # what the tagger says of the turnaround there is, whole and per view
        template, cells = parts_gen.template3(folder)
        turn = Image.open(folder / "turnaround.png").convert("RGB")
        turn.save(out / f"{name}_old.png")
        print(name, "tagger on old turnaround:", sheet_gen.clothes_only(sheet_gen.tags(out / f"{name}_old.png", settings, threshold=0.2, log=lambda t: None)))
        for view, (x0, x1) in cells.items():
            turn.crop((x0, 0, x1, turn.height)).save(out / f"{name}_old_{view}.png")
            print("   ", view, sheet_gen.clothes_only(sheet_gen.tags(out / f"{name}_old_{view}.png", settings, threshold=0.2, log=lambda t: None)))
        data = corrected(parts_gen.read_plan(folder), name)
        key = json.loads((folder / "parts_gen.json").read_text(encoding="utf-8")).get("key")
        text = parts_gen.TURN_TEXT.format(outfit=parts_gen.outfit_words(data), **parts_gen.tone(key))
        for seed in seeds:
            picture = klein.edit(text, [parts_gen.shown(template, key), parts_gen._reference(CHARACTERS[name])], template.size, seed)
            back = parts_gen.seen(template, picture, key)
            back.save(out / f"{name}_s{seed}.png")
            result = parts_gen.check(template, back, cells, None)
            print(name, "seed", seed, parts_gen.shift_text(result))
            with open(out / "log.jsonl", "a", encoding="utf-8") as file:
                file.write(json.dumps({"out": f"{name}_s{seed}.png", "seed": seed, "text": text, "shift": parts_gen.shift_text(result)}, ensure_ascii=False) + "\n")
        rows = [Image.open(out / f"{name}_old.png")] + [Image.open(out / f"{name}_s{seed}.png") for seed in seeds]
        sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "white")
        y = 0
        for row in rows:
            sheet.paste(row, (0, y))
            y += row.height
        sheet.resize((sheet.width // 2, sheet.height // 2)).save(WORK / "exp" / f"_p6_{name}.jpg", quality=88)


def final(names: list[str], build: bool = True, auto: bool = False, redo=()) -> None:
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    out = WORK / "out" if build else None
    for name in names:
        started = time.time()
        folder = WORK / "final" / name
        if name == "sheet":
            result = parts_gen.from_sheet(READY_SHEET, folder, settings, out=out, name="final_sheet", template_from=TEMPLATE_FROM,
                                          parts_from=ROOT / "work" / "parts_dev" / "sample_c" / "parts")
        else:
            parts_gen.prepare(folder, None, TEMPLATE_FROM)
            if not (folder / parts_gen.PLAN_FILE).is_file():
                parts_gen.make_plan(CHARACTERS[name], folder, settings)
                shutil.copy(folder / parts_gen.PLAN_FILE, folder / "parts_plan.auto.json")
                if not auto:
                    parts_gen.write_plan(folder, corrected(parts_gen.read_plan(folder), name), CHARACTERS[name])
            result = parts_gen.from_illustration(CHARACTERS[name], folder, settings, out=out, name=f"final_{name}", template_from=TEMPLATE_FROM, redo=redo)
        for key, value in result.items():
            print(f"  {key}: {value}")
        print(f"== {name}: {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "p6":
        p6()
    elif sys.argv[1] == "final":
        final([word for word in sys.argv[2:] if not word.startswith("--")], build="--nobuild" not in sys.argv, auto="--auto" in sys.argv,
              redo=[item for word in sys.argv[2:] if word.startswith("--redo=") for item in word[7:].split(",")])
