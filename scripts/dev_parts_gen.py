"""Experiments for kk2vrc\\parts_gen.py: which instruction gives a registered three-view layer of ONE outfit part.

    python scripts\\dev_parts_gen.py p1 [p2 ...]      run an experiment (pictures that exist are kept)
    python scripts\\dev_parts_gen.py run sample_c sample_a sample_b sheet [--redo=03,tidy]
                                                      THE WHOLE WAY (parts_gen.from_illustration / from_sheet): pictures, breakdown.png,
                                                      sheet layers and the package in work\\parts_pipeline\\out\\parts_<name> (starts Unity)
    python scripts\\dev_parts_gen.py layers sample_a     the same without the package (no Unity)

Pictures and log.jsonl (every instruction with its picture) are in work\\parts_pipeline\\exp.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kk2vrc import klein  # noqa: E402

EXP = ROOT / "work" / "parts_pipeline" / "exp"
SPIKE = ROOT / "work" / "klein_spike"
SHEET = ROOT / "work" / "sheet_sample_a_f"
CELLS = {"front": (0, 688), "left": (688, 1120), "back": (1120, 1808)}
CHARACTERS = {"sample_c": SPIKE / "inputs/sample_c_char.png", "sample_a": SPIKE / "inputs/sample_a.png", "sample_b": SPIKE / "inputs/sample_b.png"}
THREE = SPIKE / "inputs/body_three.png"
TURN = {"sample_c": SPIKE / "e5_three_views/sample_c_three_s1.png", "sample_a": SPIKE / "e5_three_views/sample_a_three_s1.png"}
PARTS = {
    "sample_c": {
        "jacket": "the blue cropped sailor-collar jacket with white cuffs",
        "swimsuit": "the black high-neck one-piece swimsuit",
        "stockings": "the grey thigh-high stockings with garter straps",
        "boots": "the blue ankle boots with buckle",
        "gloves": "the black gloves",
        "scarf": "the teal neckerchief with gold star clasp",
        "frills": "the white and blue frilled thigh garters",
    },
    "sample_a": {
        "dress": "the blue floral kimono-style dress with striped obi sash and pointed layered skirt panels",
        "scarf": "the long dark scarf with teal lining and purple ends",
        "sleeves": "the see-through black detached sleeves",
        "legwear": "the one long patterned black stocking and one short black sock with fishnet tops",
        "shoes": "the white sandals",
    },
}
KEEP3 = ("The three mannequins stay exactly as in image 1: same light grey bodies, same poses, same sizes, same positions, bald grey heads "
         "without face or hair. White background.")
WORDINGS = {
    # a: bare three-view template + the illustration
    "a": (["three", "illu"],
          "Image 1 shows the same grey mannequin three times: from the front, from the side and from behind. Dress all three only in {part} of "
          "the character in image 2, each shown from its own direction (front, side, back), fitted to the body. Nothing else: no other piece "
          "of clothing, no hair; everywhere else the bare grey mannequin shows. " + KEEP3),
    # b: the finished turnaround edited in place
    "b": (["turn"],
          "The picture shows a grey mannequin three times (front, side, back) wearing a complete outfit. Take off everything except {part}: "
          "remove every other piece of clothing from all three and show the bare light grey mannequin body where it was. {Part} stays exactly "
          "where and as it is in each view. Same poses, sizes and positions, bald grey heads. White background."),
    # b2: the same with the bare template shown as well
    "b2": (["turn", "three"],
           "Image 1 shows a grey mannequin three times (front, side, back) wearing a complete outfit; image 2 shows the same three mannequins "
           "bare. Show the bare mannequins of image 2 wearing only {part} of image 1, exactly where and as it is in image 1 in each view. Every "
           "other piece of clothing is taken off: there the bare light grey mannequin of image 2 shows. Same poses, sizes and positions. "
           "White background."),
    # c: bare template + the turnaround as the reference
    "c": (["three", "turn"],
          "Image 1 shows the same bare grey mannequin three times: from the front, from the side and from behind. Image 2 shows the same three "
          "mannequins wearing a complete outfit. Put only {part} of image 2 on the three mannequins of image 1, each exactly as in the same "
          "view of image 2. Nothing else: no other piece of clothing; everywhere else the bare grey mannequin shows. " + KEEP3),
}


def _font(size: int):
    for name in ("malgun.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def run_jobs(jobs: list[dict]) -> None:
    """A job: {"out": path under EXP, "text", "refs": [absolute paths], "size", "seed"}."""
    log = EXP / "log.jsonl"
    for job in jobs:
        out = EXP / job["out"]
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        references = [klein.flat(Image.open(path)) for path in job.get("refs", [])]
        picture, seconds = klein.timed(job["text"], references, tuple(job.get("size", (1808, 1024))), int(job.get("seed", 1)))
        picture.save(out)
        with open(log, "a", encoding="utf-8") as file:
            file.write(json.dumps(dict(job, refs=[str(path) for path in job.get("refs", [])], seconds=round(seconds, 1), time=time.strftime("%H:%M:%S")),
                                  ensure_ascii=False) + "\n")
        print(f"{seconds:6.1f} s  {job['out']}", flush=True)


def outline(template: Image.Image, drawn: Image.Image) -> Image.Image:
    """The drawn picture with the template body's outline in red."""
    from scipy import ndimage

    drawn = drawn.convert("RGB").resize(template.size, Image.LANCZOS) if drawn.size != template.size else drawn.convert("RGB")
    body = np.asarray(template.convert("L")) < 246
    edge = body & ~ndimage.binary_erosion(body, iterations=1)
    out = np.asarray(drawn).copy()
    out[edge] = (255, 0, 0)
    return Image.fromarray(out)


def measure3(picture: Image.Image, template: Image.Image | None = None) -> dict:
    """Per view: worst shift of the bare parts, outline median, and how much the mannequin's grey changed."""
    template = template or Image.open(THREE)
    out = {}
    for view, (x0, x1) in CELLS.items():
        base, cell = template.crop((x0, 0, x1, 1024)), picture.crop((x0, 0, x1, 1024))
        shift = klein.measure_shift(base, cell)
        out[view] = {"worst": shift["worst"], "median": shift["outline"]["median"], "p95": shift["outline"]["p95"], "coverage": shift["outline"]["coverage"],
                     "parts": len(shift["parts"]), "whole": [shift["whole"]["dx"], shift["whole"]["dy"]], "grey": round(klein.mannequin_kept(base, cell), 1),
                     "bare": shift["bare"]}
    return out


def label3(result: dict) -> str:
    return "  ".join(f"{view[0].upper()} {value['worst']}px/med{value['median']}/g{value['grey']:.0f}" for view, value in result.items())


def contact(path: Path, rows: list[list[tuple[str, object]]], cell=(760, 430), title: str = "") -> Path:
    font, small = _font(18), _font(14)
    label_height = 40
    columns = max(len(row) for row in rows)
    top = 34 if title else 0
    sheet = Image.new("RGB", (columns * (cell[0] + 8) + 8, top + len(rows) * (cell[1] + label_height + 8) + 8), (236, 236, 236))
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((10, 6), title, fill=(0, 0, 0), font=font)
    for r, row in enumerate(rows):
        for c, (label, source) in enumerate(row):
            x, y = 8 + c * (cell[0] + 8), top + 8 + r * (cell[1] + label_height + 8)
            draw.rectangle((x, y, x + cell[0] - 1, y + cell[1] + label_height - 1), fill=(255, 255, 255))
            if source is not None:
                picture = source if isinstance(source, Image.Image) else (Image.open(source) if Path(source).exists() else None)
                if picture is not None:
                    picture = klein.flat(picture)
                    picture.thumbnail(cell, Image.LANCZOS)
                    sheet.paste(picture, (x + (cell[0] - picture.width) // 2, y + label_height + (cell[1] - picture.height) // 2))
                else:
                    draw.text((x + 6, y + label_height + 6), "(missing)", fill=(200, 0, 0), font=small)
            for index, line in enumerate(label.split("\n")[:2]):
                draw.text((x + 5, y + 2 + index * 18), line, fill=(0, 0, 0) if index == 0 else (90, 90, 90), font=small)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, "JPEG", quality=88)
    return path


def crop_body(picture: Image.Image) -> Image.Image:
    """The rows of a 1808x1024 three-view picture that hold the figures (the template is empty above and below)."""
    return picture.crop((0, 90, picture.width, 1010))


def p1(wordings=("a", "b", "b2", "c"), seeds=(1, 2), who=("sample_c", "sample_a")) -> None:
    """Per-part three-view layers, four ways."""
    jobs = []
    sources = lambda name: {"three": THREE, "illu": CHARACTERS[name], "turn": TURN[name]}  # noqa: E731
    for name in who:
        for wording in wordings:
            refs, text = WORDINGS[wording]
            for part, words in PARTS[name].items():
                for seed in seeds:
                    jobs.append({"out": f"p1/{name}_{part}_{wording}_s{seed}.png", "seed": seed, "size": [1808, 1024],
                                 "refs": [sources(name)[ref] for ref in refs],
                                 "text": text.format(part=words, Part=words[0].upper() + words[1:])})
    run_jobs(jobs)
    results_path = EXP / "p1" / "measure.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    template = Image.open(THREE)
    for name in who:
        for wording in wordings:
            rows = []
            for part in PARTS[name]:
                row = []
                for seed in seeds:
                    key = f"{name}_{part}_{wording}_s{seed}"
                    path = EXP / "p1" / f"{key}.png"
                    if not path.exists():
                        continue
                    picture = Image.open(path)
                    if key not in results:
                        results[key] = measure3(picture, template)
                    row.append((f"{part} seed {seed}\n{label3(results[key])}", crop_body(outline(template, picture))))
                rows.append(row)
            results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
            head = [[(f"{name}: illustration", CHARACTERS[name]), (f"{name}: turnaround used by b, b2, c", crop_body(Image.open(TURN[name])))]]
            contact(EXP / f"_p1_{name}_{wording}.jpg", head + rows,
                    title=f"P1 one part, three views - {name}, way {wording} (refs {WORDINGS[wording][0]}). red = template outline; label: worst shift px / outline median / grey change per view")
    for key, value in results.items():
        print(f"{key:34s} {label3(value)}")


# ---- P2: the turnaround, from the illustration or from an A-pose redrawing of it ---------------------------

APOSE_TEXT = ("Redraw the same character standing straight and symmetric, front view, full body from head to feet, arms held straight away from the "
              "body at 45 degrees (A-pose), legs slightly apart, wearing exactly the same outfit with every detail. Plain white background, flat even lighting.")
APOSE = {"sample_c": SPIKE / "e6_other/apose/sample_c_apose_s1.png", "sample_a": SPIKE / "e6_other/apose/sample_a_apose_s2.png", "sample_b": EXP / "p2/sample_b_apose_s1.png"}
TURN_TEXT = ("Image 1 shows the same grey mannequin three times: from the front, from the side and from behind. Dress all three in the complete outfit of "
             "the character in {source}: {outfit}. The same outfit on all three, each shown from its own direction (front, side, back). Only the clothes, "
             "not her hair or face. The three mannequins stay exactly as in image 1: same grey bodies, same poses, same sizes, same positions, bald grey "
             "heads. White background.")


def planned(name: str) -> dict:
    from kk2vrc import parts_gen
    return parts_gen.plan(json.loads((ROOT / "work/parts_pipeline" / f"tags_{name}.json").read_text(encoding="utf-8")))


def p2(seeds=(1, 2, 3), who=("sample_c", "sample_a", "sample_b")) -> None:
    from kk2vrc import parts_gen

    run_jobs([{"out": f"p2/sample_b_apose_s{seed}.png", "seed": seed, "size": [832, 1248], "refs": [CHARACTERS["sample_b"]], "text": APOSE_TEXT} for seed in (1, 2)])
    jobs = []
    variants = {"illu": (lambda name: [THREE, CHARACTERS[name]], "image 2"), "apose": (lambda name: [THREE, APOSE[name]], "image 2"),
                "both": (lambda name: [THREE, APOSE[name], CHARACTERS[name]], "image 2 (image 3 shows her again, in her original pose, for the details)")}
    for name in who:
        outfit = parts_gen.outfit_words(planned(name))
        for variant, (refs, source) in variants.items():
            for seed in seeds:
                jobs.append({"out": f"p2/{name}_turn_{variant}_s{seed}.png", "seed": seed, "size": [1808, 1024], "refs": refs(name),
                             "text": TURN_TEXT.format(source=source, outfit=outfit)})
    run_jobs(jobs)
    results_path = EXP / "p2" / "measure.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    template = Image.open(THREE)
    for name in who:
        rows = [[(f"{name}: illustration", CHARACTERS[name]), (f"{name}: A-pose redrawing", APOSE[name])]]
        for variant in variants:
            row = []
            for seed in seeds:
                key = f"{name}_turn_{variant}_s{seed}"
                picture = Image.open(EXP / "p2" / f"{key}.png")
                if key not in results:
                    results[key] = measure3(picture, template)
                row.append((f"from {variant}, seed {seed}\n{label3(results[key])}", crop_body(outline(template, picture))))
            rows.append(row)
        results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
        contact(EXP / f"_p2_{name}.jpg", rows, title=f"P2 turnaround - {name}: reference = illustration / A-pose redrawing / both. Outfit words from the tagger rules, uncorrected")
    for key, value in results.items():
        print(f"{key:34s} {label3(value)}")


# ---- P1b: more ways for one part ---------------------------------------------------------------------------

SHORT = {"sample_c": {"jacket": "jacket", "swimsuit": "swimsuit", "stockings": "stockings and garter straps", "boots": "boots", "gloves": "gloves",
                    "scarf": "neckerchief", "frills": "frills"},
         "sample_a": {"dress": "dress", "scarf": "scarf", "sleeves": "sleeves", "legwear": "stockings and socks", "shoes": "shoes"}}
KEEP1 = ("The mannequin stays exactly as in image 1: same light grey body, same pose, same size, same position in the frame, bald grey head "
         "without face or hair. White background.")
WORDINGS.update({
    # a with the A-pose redrawing of the character instead of the posed illustration
    "aap": (["three", "apose"], WORDINGS["a"][1]),
    # c with the other parts named as not wanted
    "c2": (["three", "turn"],
           "Image 1 shows the same bare grey mannequin three times: from the front, from the side and from behind. Image 2 shows the same three "
           "mannequins wearing a complete outfit. Put only {part} of image 2 on the three mannequins of image 1, each exactly as in the same "
           "view of image 2. Leave every other piece of image 2 away: no {others}. Everywhere else the bare grey mannequin shows. " + KEEP3),
    # a with the turnaround as a third picture
    "a3": (["three", "illu", "turn"],
           "Image 1 shows the same grey mannequin three times: from the front, from the side and from behind. Dress all three only in {part} of "
           "the character in image 2, each shown from its own direction (front, side, back), fitted to the body. Image 3 shows how the whole outfit "
           "sits on these mannequins: take only {part} from it. Nothing else: no {others}, no hair; everywhere else the bare grey mannequin shows. " + KEEP3),
})
D_TEXT = ("Image 1 is a bare grey mannequin; image 2 is the same mannequin wearing a complete outfit. Put only {part} of image 2 on the mannequin of "
          "image 1, exactly where and as it is in image 2. The mannequin wears nothing else: no {others}; everywhere else the bare grey body shows. " + KEEP1)


def _others(name: str, part: str) -> str:
    names = [words for key, words in SHORT[name].items() if key != part]
    return ", no ".join(names)


def p1b(wordings=("c2", "aap", "a3", "d"), seeds=(1, 2), who=("sample_c",), tag="p1b") -> None:
    jobs = []
    template = Image.open(THREE)
    (EXP / tag).mkdir(parents=True, exist_ok=True)
    for name in who:
        sources = {"three": THREE, "illu": CHARACTERS[name], "turn": TURN[name], "apose": APOSE[name]}
        for view, (x0, x1) in CELLS.items():
            template.crop((x0, 0, x1, 1024)).save(EXP / tag / f"_body_{view}.png")
            Image.open(TURN[name]).crop((x0, 0, x1, 1024)).save(EXP / tag / f"_turn_{name}_{view}.png")
        for wording in wordings:
            for part, words in PARTS[name].items():
                for seed in seeds:
                    fill = {"part": words, "Part": words[0].upper() + words[1:], "others": _others(name, part)}
                    if wording == "d":
                        for view, (x0, x1) in CELLS.items():
                            jobs.append({"out": f"{tag}/views/{name}_{part}_d_s{seed}_{view}.png", "seed": seed, "size": [x1 - x0, 1024],
                                         "refs": [EXP / tag / f"_body_{view}.png", EXP / tag / f"_turn_{name}_{view}.png"], "text": D_TEXT.format(**fill)})
                    else:
                        refs, text = WORDINGS[wording]
                        jobs.append({"out": f"{tag}/{name}_{part}_{wording}_s{seed}.png", "seed": seed, "size": [1808, 1024],
                                     "refs": [sources[ref] for ref in refs], "text": text.format(**fill)})
    run_jobs(jobs)
    results_path = EXP / tag / "measure.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    for name in who:
        for wording in wordings:
            rows = []
            for part in PARTS[name]:
                row = []
                for seed in seeds:
                    key = f"{name}_{part}_{wording}_s{seed}"
                    path = EXP / tag / f"{key}.png"
                    if wording == "d" and not path.exists():
                        picture = Image.new("RGB", (1808, 1024), (255, 255, 255))
                        for view, (x0, x1) in CELLS.items():
                            picture.paste(Image.open(EXP / tag / "views" / f"{key}_{view}.png"), (x0, 0))
                        picture.save(path)
                    picture = Image.open(path)
                    if key not in results:
                        results[key] = measure3(picture, template)
                    row.append((f"{part} seed {seed}\n{label3(results[key])}", crop_body(outline(template, picture))))
                rows.append(row)
            results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
            contact(EXP / f"_{tag}_{name}_{wording}.jpg", rows,
                    title=f"{tag} one part, three views - {name}, way {wording}. red = template outline; label: worst shift px / outline median / grey change per view")


def p1c() -> None:
    """The two ways that worked on sample_c, on Sample A (whose outfit is entangled: scarf over dress over sleeves)."""
    p1b(wordings=("a3", "c2"), who=("sample_a",), tag="p1c")


# ---- P4: a mannequin in a key colour (white cloth cannot be cut from the grey one) ------------------------------

KEY_TEXT = ("Image 1 shows the same plain {key} mannequin three times, on a pale {key} background: from the front, from the side and from behind. "
            "Dress all three only in {part} of the character in image 2, each shown from its own direction (front, side, back), fitted to the body. "
            "Nothing else: no other piece of clothing, no hair; everywhere else the bare {key} mannequin shows. The three mannequins stay exactly as "
            "in image 1: same {key} bodies, same poses, same sizes, same positions, bald {key} heads without face or hair. The same flat pale {key} "
            "background, no shadows.")
KEY_TURN = ("Image 1 shows the same plain {key} mannequin three times, on a pale {key} background: from the front, from the side and from behind. Dress "
            "all three in the complete outfit of the character in image 2: {outfit}. The same outfit on all three, each shown from its own direction "
            "(front, side, back). Only the clothes, not her hair or face. The three mannequins stay exactly as in image 1: same {key} bodies, same "
            "poses, same sizes, same positions, bald {key} heads. Bare parts of the body stay {key}, never skin-coloured. The same flat pale {key} "
            "background, no shadows.")
P4_PARTS = {"sample_c": ("magenta", {"jacket": "the blue cropped sailor-collar jacket with white cuffs", "frills": "the white and blue frilled thigh garters",
                                   "stockings": "the grey thigh-high stockings with garter straps"}),
            "sample_a": ("green", {"shoes": "the white sandals", "sleeves": "the see-through black detached sleeves"}),
            "sample_b": ("green", {"top": "the white sleeveless cropped wrap shirt", "boots": "the white knee-high boots", "skirt": "the red pleated mini skirt with white belt"})}


def p4(seeds=(1, 2)) -> None:
    from kk2vrc import parts_gen

    template = Image.open(THREE)
    (EXP / "p4").mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, (key, parts_of) in P4_PARTS.items():
        klein.keyed(template, key).save(EXP / "p4" / f"_three_{key}.png")
        for seed in seeds:
            jobs.append({"out": f"p4/{name}_turn_s{seed}.png", "seed": seed, "size": [1808, 1024], "refs": [EXP / "p4" / f"_three_{key}.png", CHARACTERS[name]],
                         "text": KEY_TURN.format(key=key, outfit=parts_gen.outfit_words(planned(name)))})
        for part, words in parts_of.items():
            for seed in seeds:
                jobs.append({"out": f"p4/{name}_{part}_s{seed}.png", "seed": seed, "size": [1808, 1024], "refs": [EXP / "p4" / f"_three_{key}.png", CHARACTERS[name]],
                             "text": KEY_TEXT.format(key=key, part=words)})
    run_jobs(jobs)
    rows = []
    for name, (key, parts_of) in P4_PARTS.items():
        for part in ["turn"] + list(parts_of):
            for seed in seeds:
                picture = Image.open(EXP / "p4" / f"{name}_{part}_s{seed}.png")
                back = klein.unkeyed(picture, key)
                result = measure3(back, template)
                dark = Image.new("RGBA", picture.size, (38, 42, 52, 255))
                for view, (x0, x1) in CELLS.items():
                    dark.alpha_composite(klein.cut_keyed(picture.crop((x0, 0, x1, 1024)), key, template.crop((x0, 0, x1, 1024))), (x0, 0))
                rows.append([(f"{name} {part} seed {seed} ({key} mannequin)\n{label3(result)}", crop_body(picture)),
                             ("the same, mannequin made grey again (what is measured), red = template outline", crop_body(outline(template, back))),
                             ("cut by colour, on dark", crop_body(dark.convert("RGB")))])
                print(f"{name}_{part}_s{seed:<20d} {label3(result)}")
    contact(EXP / "_p4_key_colour.jpg", rows, cell=(700, 400), title="P4 mannequin in a key colour: picture / un-keyed with outline / cut by colour")


# ---- the whole way (stage 2): illustration or ready sheet -> parts -> breakdown -> layers -> package -------------

WHOLE = ROOT / "work" / "parts_pipeline"
ILLUSTRATIONS = {"sample_c": SPIKE / "inputs" / "sample_c_char.png", "sample_a": Path(r"<REF_IMAGES>/reference_a.png"),
                 "sample_b": ROOT / "refs" / "sample_b_ninja.png"}
READY_SHEET = Path(r"<REF_IMAGES>/reference_breakdown.jpg")


def whole(names: list[str], build: bool = True, redo=()) -> None:
    """run <name>... : parts_gen.from_illustration (sample_c | sample_a | sample_b) or from_sheet ("sheet" = reference_breakdown.jpg, using
    the reading in work\\parts_dev\\sample_c\\parts) into work\\parts_pipeline\\<name>, package into ...\\out\\parts_<name>.
    Finished pictures are kept; "layers" instead of "run" stops before Unity."""
    from kk2vrc import parts_gen

    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    out = WHOLE / "out" if build else None
    for name in names:
        started = time.time()
        if name == "sheet":
            result = parts_gen.from_sheet(READY_SHEET, WHOLE / "sample_c_sheet", settings, out=out, name="parts_sample_c_sheet", template_from=SHEET,
                                          parts_from=ROOT / "work" / "parts_dev" / "sample_c" / "parts", redo=redo)
        else:
            result = parts_gen.from_illustration(ILLUSTRATIONS[name], WHOLE / name, settings, out=out, name=f"parts_{name}", template_from=SHEET, redo=redo)
        for key, value in result.items():
            print(f"  {key}: {value}")
        print(f"== {name}: {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] and sys.argv[1] in ("run", "layers"):
        for stream in (sys.stdout, sys.stderr):
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        chosen = [word for word in sys.argv[2:] if not word.startswith("--redo=")]
        again = [item for word in sys.argv[2:] if word.startswith("--redo=") for item in word[7:].split(",")]
        whole(chosen, build=sys.argv[1] == "run", redo=again)
        sys.exit(0)
    for name in sys.argv[1:]:
        globals()[name]()
