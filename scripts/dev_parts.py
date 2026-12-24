"""Developer check of the outfit breakdown code (kk2vrc/parts.py). CPU only, a few minutes.

    python scripts/dev_parts.py [picture]         default picture: the user's example, _docs/refImage/reference_breakdown.jpg

What it does, everything under work/parts_dev/:
  1. reads the example sheet into  sample_c/parts  and scores it against what a person reads in it,
     once with OCR and once without (the way it must still work when Windows OCR is missing); then the
     same example made smaller and larger, as a JPEG, inside a dark margin and on a larger white canvas
     (the scores then also say whether each picture is the one that stands at that place);
  2. composes  sample_c/breakdown.png  from that and reads it back, by its embedded text and by looking;
     composes the read-back again (must come out the same), checks that a part switched off survives the
     way through a sheet, and that a sheet whose embedded text was tampered with does no harm;
  3. builds synthetic sheets with known content from the example's cut-outs (other sizes, other panel
     arrangement, no illustration, Korean / Japanese / English captions, a pale paper colour, JPEG, scaled
     to 60 % and 150 %, 1 part and 22 parts), reads each one as a mere picture and scores the reading;
  4. reads sheets drawn by hand in another layout (scripts/dev_parts_draw.py): white garments drawn as
     outlines, two rows of pictures in a panel, a thick dark frame, a short wide sheet with a tall title;
  5. composes sheets that used to go wrong: 24 parts with several views and notes, one thumbnail among
     normal cut-outs; and runs a parts.json with typical slips of the hand through load;
  6. writes  scores.json  and, for the eye,  sample_c/cutouts_dark_grey.png  (the cut-outs on dark and grey).
"""
import copy
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from kk2vrc import parts  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev_parts_draw as drawn  # noqa: E402

WORK = ROOT / "work" / "parts_dev"
EXAMPLE = ROOT.parent.parent / "_docs" / "refImage" / "reference_breakdown.jpg"

# What a person reads in the example: id -> (views {name: (guessed, count)}, some note is marked guessed)
EXPECTED = {
    "01": ({"front": (False, 1), "back": (True, 1), "side": (True, 1)}, False),
    "02": ({"front": (False, 1), "back": (False, 1)}, True),
    "03": ({"front": (False, 2)}, False),
    "04": ({"front": (False, 1)}, True),
    "05": ({"front": (False, 2)}, True),
    "06": ({"front": (False, 2)}, True),
    # the side caption reads "外側面・ヒールの高さは推定": what it says beyond the side is kept as a guessed note
    "07": ({"front": (False, 1), "side": (True, 1)}, True),
    "08": ({"front": (False, 1)}, True),
    "09": ({"front": (False, 1)}, False),
    "10": ({"front": (False, 2)}, False),
    "11": ({"front": (False, 1)}, False),
    "12": ({"front": (False, 1)}, False),
    "13": ({"front": (False, 1)}, True),
}
EXPECTED_KINDS = {"01": "top", "02": "bodysuit", "03": "frill", "04": "neckwear", "05": "gloves", "06": "legwear", "07": "footwear",
                  "08": "hair", "09": "accessory", "10": "accessory", "11": "eyewear", "12": "headwear", "13": "prop"}


def expected_truth() -> dict:
    return {"parts": [{"id": number, "use": True, "views": {name: {"guessed": guessed, "count": count} for name, (guessed, count) in views.items()},
                       "notes": [{"text": "", "guessed": True}] if note else []} for number, (views, note) in EXPECTED.items()]}


def line(name: str, score: dict, seconds: float | None = None) -> str:
    cells = "  ".join(f"{key} {score[key][0]}/{score[key][1]}" for key in ("parts", "views", "guessed", "counts", "notes", "kinds", "places") if key in score)
    text = f"{name:<30} {cells}" + (f"  extra {score['extra']}" if score.get("extra") else "") + (f"  ({seconds:.1f}s)" if seconds is not None else "")
    if "warnings" in score:
        text += f"  warnings {len(score['warnings'])}"
    for miss in score["misses"]:
        text += f"\n{'':<30}   - {miss}"
    return text


def clean(folder: Path) -> Path:
    """A test's output folder, emptied: reading into a folder that has parts moves them aside (parts_old_*), which is
    right for a user and only litter here."""
    if folder.exists():
        shutil.rmtree(folder)
    return folder


def read_scored(picture: Path, folder: Path, truth: dict, places: dict | None = None, use_ocr: bool = True, reference: list | None = None) -> dict:
    """Read a picture and score it. Without OCR the numbers are the order on the sheet, so each part is first given
    the number of the part that stands at the same place (`reference`: [(id, box of its first picture)])."""
    started = time.time()
    try:
        parts.read_sheet(picture, clean(folder), log=quiet, use_ocr=use_ocr)
    except RuntimeError as error:
        return {"failed": str(error), "misses": [f"FAILED: {error}"], "parts": (0, len(truth["parts"]))}
    got = parts.load(folder)
    if reference is not None:
        for part in got["parts"]:
            box = next(iter(part["views"].values()))["box"]
            match = next((number for number, other in reference
                          if min(box[2], other[2]) > max(box[0], other[0]) and min(box[3], other[3]) > max(box[1], other[1])), None)
            part["id"] = match if match else "x" + part["id"]
    score = parts.compare(truth, got, places)
    score["warnings"] = got.get("reading", {}).get("warnings", [])
    score["seconds"] = round(time.time() - started, 1)
    return score


def with_chunk(sheet: Path, target: Path, change=None, paint=None, flip: bool = False) -> Path:
    """A copy of a composed sheet with its text chunk altered (`change(stored)`) or its pixels changed while the chunk stays."""
    from PIL import PngImagePlugin

    stored = json.loads(parts._png_text(sheet, parts.CHUNK_KEY))
    if change:
        change(stored)
    image = Image.open(sheet).convert("RGB")
    if paint:
        paint(image)
    if flip:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
    info = PngImagePlugin.PngInfo()
    info.add_itxt(parts.CHUNK_KEY, json.dumps(stored, ensure_ascii=False), zip=True)
    image.save(target, pnginfo=info)
    return target


def quiet(_text):
    pass


def same_place(a: dict, b: dict) -> bool:
    """Whether two readings of one sheet mean the same panel: their first pictures overlap."""
    one, two = next(iter(a["views"].values()))["box"], next(iter(b["views"].values()))["box"]
    return min(one[2], two[2]) > max(one[0], two[0]) and min(one[3], two[3]) > max(one[1], two[1])


def make_parts(folder: Path, source: Path, spec: list[dict], title: str, with_reference: bool) -> dict:
    """A parts folder with known content, its pictures taken from the cut-outs of the example."""
    if folder.exists():
        shutil.rmtree(folder)
    target = folder / "parts"
    target.mkdir(parents=True)
    data = {"version": 1, "title": title, "source": {"kind": "illustration", "file": "synthetic"}, "parts": []}
    for index, item in enumerate(spec, start=1):
        number = f"{index:02d}"
        known = parts.classify_name(item["name"])
        entry = {"id": number, "folder": f"{number}_{known['slug']}", "name": item["name"], "name_ko": item.get("name_ko", known["name_ko"]),
                 "kind": known["kind"], "views": {}, "notes": [{"text": text, "guessed": guessed} for text, guessed in item.get("notes", [])], "use": True}
        if item.get("scale"):
            entry["scale"] = item["scale"]
        (target / entry["folder"]).mkdir()
        for view, (picture, guessed, count) in item["views"].items():
            image = Image.open(source / picture).convert("RGBA")
            if item.get("mirror") and view != "front":
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
            image.save(target / entry["folder"] / f"{view}.png")
            entry["views"][view] = {"file": f"{view}.png", "guessed": guessed, "count": count, "caption": ""}
        data["parts"].append(entry)
    if with_reference and (source / "reference.png").is_file():
        shutil.copy(source / "reference.png", target / "reference.png")
    parts.save(folder, data)
    return data


def synthetic_specs() -> dict:
    b, s, f = "01_bolero", "02_swimsuit", "03_frill"
    korean = [
        {"name": "세일러 칼라 볼레로", "views": {"front": (f"{b}/front.png", False, 1), "back": (f"{b}/back.png", False, 1), "side": (f"{b}/side.png", True, 1)},
         "notes": [("안감 색은 추정", True)], "scale": 1.0},
        {"name": "검은 수영복", "views": {"front": (f"{s}/front.png", False, 1), "back": (f"{s}/back.png", True, 1), "side": (f"{s}/front.png", True, 1),
                                     "other": (f"{s}/back.png", True, 1)}, "notes": [("옆선은 원화에 보임", False)], "scale": 1.0},
        {"name": "하프 장갑", "views": {"front": ("05_gloves/front.png", False, 2), "back": ("05_gloves/front.png", True, 2)}, "mirror": True, "scale": 1.0},
        {"name": "니삭스", "views": {"front": ("06_socks/front.png", False, 2)}, "notes": [("좌우 같은 모양", False), ("발끝 모양은 추정", True)], "scale": 1.0},
        {"name": "쇼트 부츠", "views": {"front": ("07_boots/front.png", True, 1), "side": ("07_boots/side.png", False, 1)}, "scale": 1.0},
        {"name": "헤일로", "views": {"front": ("12_halo/front.png", False, 1)}, "scale": 1.0},
    ]
    japanese = [
        {"name": "三つ編みウィッグ", "views": {"front": ("08_wig/front.png", False, 1)}, "notes": [("三つ編みの長さは推定", True)]},
        {"name": "ショートブーツ", "views": {"front": ("07_boots/front.png", False, 1), "side": ("07_boots/side.png", True, 1), "back": ("07_boots/front.png", True, 1)}},
        {"name": "ヘアリボン", "views": {"front": ("10_hair_ribbon/front.png", False, 2)}},
        {"name": "二段フリル", "views": {"front": (f"{f}/front.png", False, 2)}, "notes": [("左右各1点", False)]},
        {"name": "セーラーカラーのボレロ", "views": {"front": (f"{b}/front.png", False, 1), "back": (f"{b}/back.png", True, 1)}},
        {"name": "アンダーリム眼鏡", "views": {"front": ("11_glasses/front.png", False, 1)}},
        {"name": "スカーフ", "views": {"front": ("04_scarf/front.png", False, 1), "back": ("04_scarf/front.png", True, 1)}, "notes": [("結び目の裏は推定", True)]},
        {"name": "ひし形の髪飾り", "views": {"front": ("09_hair_ornament/front.png", False, 1)}},
        {"name": "リボン付きの小道具", "views": {"front": ("13_prop/front.png", False, 1)}, "notes": [("全長は推定", True)]},
    ]
    names = ["sailor bolero", "black swimsuit", "frill", "scarf", "half gloves", "knee socks", "short boots", "braided wig", "hair ornament",
             "hair ribbon", "glasses", "halo", "prop with ribbon"]
    folders = ["01_bolero", "02_swimsuit", "03_frill", "04_scarf", "05_gloves", "06_socks", "07_boots", "08_wig", "09_hair_ornament",
               "10_hair_ribbon", "11_glasses", "12_halo", "13_prop"]
    pairs = {"03_frill", "05_gloves", "06_socks", "10_hair_ribbon"}
    english = []
    for index in range(22):
        k = index % 13
        views = {"front": (f"{folders[k]}/front.png", False, 2 if folders[k] in pairs else 1)}
        if index % 3 == 0 and folders[k] in ("01_bolero", "02_swimsuit"):
            views["back"] = (f"{folders[k]}/back.png", True, 1)
        if index % 4 == 1 and folders[k] == "07_boots":
            views["side"] = (f"{folders[k]}/side.png", index % 2 == 1, 1)
        item = {"name": names[k] + ("" if index < 13 else " B"), "name_ko": names[k] + ("" if index < 13 else " B"), "views": views}
        if index % 5 == 2:
            item["notes"] = [("length is guessed", True)]
        english.append(item)
    one = [{"name": "세일러 칼라 볼레로", "views": {"front": (f"{b}/front.png", False, 1), "back": (f"{b}/back.png", True, 1)},
            "notes": [("뒤는 원화에 보이지 않음", False), ("칼라 뒷모양은 추정", True)]}]
    return {
        # name: (spec, title, compose options, how the composed sheet is spoiled before it is read)
        "ko_pale_noillust_w2200": (korean, "테스트 의상 A", {"width": 2200, "background": (247, 243, 235), "illustration": False}, {}),
        "ko_pale_150pct": (korean, "테스트 의상 A", {"width": 2200, "background": (247, 243, 235), "illustration": False}, {"scale": 1.5}),
        "ja_jpeg80": (japanese, "テスト衣装 B", {"language": "ja"}, {"jpeg": 80}),
        "ja_60pct_jpeg88": (japanese, "テスト衣装 B", {"language": "ja"}, {"scale": 0.6, "jpeg": 88}),
        "en_22parts_blue": (english, "Test outfit C", {"language": "en", "background": (236, 242, 250)}, {}),
        "ko_one_part": (one, "테스트 의상 D", {}, {"jpeg": 90}),
        # Added after the reader was tuned on the six above; their misses were then fixed too.
        "round2_ko_60pct_jpeg70": (korean, "테스트 의상 E", {}, {"scale": 0.6, "jpeg": 70}),
        "round2_ja_green_130pct": (japanese[:4], "テスト衣装 F", {"language": "ja", "background": (238, 245, 236), "illustration": False, "width": 1900}, {"scale": 1.3}),
        "round2_en_22parts_60pct": (english, "Test outfit G", {"language": "en"}, {"scale": 0.6, "jpeg": 85}),
        "round2_ko_w2600_jpeg85": (korean + [dict(item, name=name) for item, name in zip(japanese[2:6], ("헤어 리본", "2단 프릴", "긴 망토", "안경"))],
                                 "테스트 의상 H", {"width": 2600}, {"jpeg": 85}),
        # Added last and never tuned on: their misses are left as they came out.
        "final_ja_w1800_jpeg75": (japanese[3:], "テスト衣装 I", {"language": "ja", "width": 1800}, {"jpeg": 75}),
        "final_ko_cream_80pct": (korean[::-1], "테스트 의상 J", {"background": (250, 244, 232)}, {"scale": 0.8}),
        "final_en_12parts_noillust_70pct": (english[5:17], "Test outfit K", {"language": "en", "illustration": False}, {"scale": 0.7, "jpeg": 90}),
        "final_ko_grey_125pct": (korean[1:5], "테스트 의상 L", {"background": (232, 232, 236)}, {"scale": 1.25, "jpeg": 92}),
    }


def spoil(sheet: Path, target: Path, how: dict) -> Path:
    """The composed sheet as someone else would hand it over: no embedded text, maybe resized, maybe a JPEG."""
    image = Image.open(sheet).convert("RGB")
    if how.get("scale"):
        image = image.resize((int(image.width * how["scale"]), int(image.height * how["scale"])), Image.LANCZOS)
    if how.get("jpeg"):
        target = target.with_suffix(".jpg")
        image.save(target, quality=how["jpeg"])
    else:
        target = target.with_suffix(".png")
        image.save(target)          # a plain save: the text chunk is gone
    return target


def cutouts_sheet(folder: Path, target: Path) -> None:
    """All cut-outs of a parts folder on a dark and on a mid-grey ground: a light fringe would show here."""
    data = json.loads((folder / "parts.json").read_text(encoding="utf-8"))
    tiles = []
    for part in data["parts"]:
        for view in part["views"].values():
            image = Image.open(folder / part["folder"] / view["file"]).convert("RGBA")
            image = image.resize((image.width * 2, image.height * 2), Image.BICUBIC)
            for ground in ((16, 16, 20), (128, 128, 128)):
                tile = Image.new("RGBA", image.size, ground + (255,))
                tile.alpha_composite(image)
                tiles.append(tile.convert("RGB"))
    width, rows, row, x = 3000, [], [], 0
    for tile in tiles:
        if x + tile.width > width and row:
            rows.append(row)
            row, x = [], 0
        row.append(tile)
        x += tile.width + 8
    rows.append(row)
    sheet = Image.new("RGB", (width, sum(max(t.height for t in r) + 8 for r in rows)), (70, 0, 70))
    y = 0
    for row in rows:
        x = 0
        for tile in row:
            sheet.paste(tile, (x, y))
            x += tile.width + 8
        y += max(t.height for t in row) + 8
    sheet.save(target)


def example_variants(original: Image.Image) -> dict:
    """The example as others would hand it over: smaller, larger, compressed, with a margin around it."""
    return {"50pct": {"scale": 0.5}, "60pct": {"scale": 0.6}, "75pct": {"scale": 0.75}, "900px": {"scale": 900 / original.width},
            "150pct": {"scale": 1.5}, "60pct_jpeg70": {"scale": 0.6, "jpeg": 70}, "jpeg50": {"jpeg": 50},
            "dark_margin30": {"pad": (30, 30, (18, 18, 22))}, "white_canvas": {"pad": (150, 100, (255, 255, 255))}}


def check_example(picture: Path, scores: dict, report: list) -> None:
    started = time.time()
    parts.read_sheet(picture, clean(WORK / "sample_c"))
    read = parts.load(WORK / "sample_c")
    seconds = time.time() - started
    if picture != EXAMPLE:
        return
    truth = expected_truth()
    scores["sample_c"] = parts.compare(truth, read)
    kinds = sum(p["kind"] == EXPECTED_KINDS.get(p["id"]) for p in read["parts"])
    scores["sample_c"]["kinds"] = (kinds, len(EXPECTED_KINDS))
    scores["sample_c"]["warnings"] = read["reading"]["warnings"]
    report.append(line("reference_breakdown.jpg (OCR ja/ko)", scores["sample_c"], seconds))
    started = time.time()
    parts.read_sheet(picture, clean(WORK / "sample_c_no_ocr"), log=quiet, use_ocr=False)
    blind = parts.load(WORK / "sample_c_no_ocr")
    seconds = time.time() - started
    # Without OCR the numbers are the order on the sheet, not the printed ones. To score the rest
    # (views, guesses, counts) each part is given the number of the part that lies at the same place.
    printed = sum(same_place(a, b) for a, b in zip(blind["parts"], read["parts"]))
    for part in blind["parts"]:
        match = next((other for other in read["parts"] if same_place(part, other)), None)
        part["id"] = match["id"] if match else "x" + part["id"]
    scores["sample_c_no_ocr"] = parts.compare(truth, blind)
    scores["sample_c_no_ocr"]["ids_as_printed"] = (printed, len(read["parts"]))
    report.append(line("reference_breakdown.jpg (no OCR)", scores["sample_c_no_ocr"], seconds) +
                  f"\n{'':<30}   numbers equal to the printed ones: {printed}/{len(read['parts'])} (they are the order on the sheet)")

    # Where each picture stands is taken from the full-size reading above (looked at in parts_check.jpg).
    original = Image.open(picture).convert("RGB")
    for name, how in example_variants(original).items():
        image, scale, dx, dy = original, how.get("scale", 1.0), 0, 0
        if scale != 1.0:
            image = image.resize((int(round(image.width * scale)), int(round(image.height * scale))), Image.LANCZOS)
        if how.get("pad"):
            dx, dy, colour = how["pad"]
            larger = Image.new("RGB", (image.width + 2 * dx, image.height + 2 * dy), colour)
            larger.paste(image, (dx, dy))
            image = larger
        file = WORK / "sample_c_variants" / (f"{name}.jpg" if how.get("jpeg") else f"{name}.png")
        file.parent.mkdir(parents=True, exist_ok=True)
        image.save(file, **({"quality": how["jpeg"]} if how.get("jpeg") else {}))
        places = {p["id"]: {view: [v["box"][0] * scale + dx, v["box"][1] * scale + dy, v["box"][2] * scale + dx, v["box"][3] * scale + dy]
                            for view, v in p["views"].items()} for p in read["parts"]}
        reference = [(number, next(iter(views.values()))) for number, views in places.items()]
        for use_ocr in (True, False):
            key = f"sample_c_{name}" + ("" if use_ocr else "_no_ocr")
            scores[key] = read_scored(file, WORK / "sample_c_variants" / (name + ("" if use_ocr else "_no_ocr")), truth, places, use_ocr,
                                      reference=None if use_ocr else reference)
            report.append(line(f"Sample C {name} {image.width}x{image.height}" + ("" if use_ocr else " (no OCR)"), scores[key], scores[key].get("seconds")))

    # The same sheet with the lines between its panels painted over (the rules under the title and over the
    # footer stay): how far the reader gets when only the headings say where a panel begins.
    pixels = np.asarray(original).copy()
    found = parts._analyse(pixels, quiet)
    ox, oy = found["offset"]
    paper = found["background"].astype(np.uint8)
    for rule in found["lines"]:
        if rule["horizontal"] and rule["at"] in (found["header"], found["footer"]):
            continue
        at, reach = rule["at"], rule["thick"] + 2
        if rule["horizontal"]:
            pixels[oy + at - reach:oy + at + reach + 1, ox + rule["start"] - 2:ox + rule["end"] + 3] = paper
        else:
            pixels[oy + rule["start"] - 2:oy + rule["end"] + 3, ox + at - reach:ox + at + reach + 1] = paper
    Image.fromarray(pixels).save(WORK / "sample_c_no_lines.png")
    scores["sample_c_no_lines"] = read_scored(WORK / "sample_c_no_lines.png", WORK / "sample_c_no_lines", truth,
                                            {p["id"]: {view: v["box"] for view, v in p["views"].items()} for p in read["parts"]})
    report.append(line("reference_breakdown.jpg, panel lines erased", scores["sample_c_no_lines"], scores["sample_c_no_lines"].get("seconds")))


def check_round_trips(scores: dict, report: list) -> None:
    sheet = parts.compose(WORK / "sample_c")
    truth = parts.load(WORK / "sample_c")
    where = parts.drawn_places(sheet)
    started = time.time()
    parts.read_sheet(sheet, clean(WORK / "sample_c_back_embedded"), log=quiet)
    back = parts.load(WORK / "sample_c_back_embedded")
    scores["own_sheet_embedded"] = parts.compare(truth, back, parts.drawn_places(sheet, tight=False))
    same = all(a["name"] == b["name"] and a["notes"] == b["notes"] and a["kind"] == b["kind"] and
               {n: (v["guessed"], v["count"], v["caption"]) for n, v in a["views"].items()} ==
               {n: (v["guessed"], v["count"], v["caption"]) for n, v in b["views"].items()} for a, b in zip(truth["parts"], back["parts"]))
    same = same and back.get("notes") == truth.get("notes") and back["title"] == truth["title"]
    report.append(line("own sheet, embedded text", scores["own_sheet_embedded"], time.time() - started) +
                  f"\n{'':<30}   names, notes, captions, sheet notes identical: {same}")
    plain = spoil(sheet, WORK / "sample_c_back_picture_sheet", {})
    scores["own_sheet_picture"] = read_scored(plain, WORK / "sample_c_back_picture", truth, where)
    report.append(line("own sheet, as a picture", scores["own_sheet_picture"], scores["own_sheet_picture"].get("seconds")))

    # Composed again from what was read back, and once more: the sheet and its pictures must stay the same.
    second = parts.compose(WORK / "sample_c_back_embedded", log=quiet)
    parts.read_sheet(second, clean(WORK / "sample_c_back_twice"), log=quiet)
    third = parts.compose(WORK / "sample_c_back_twice", log=quiet)
    with Image.open(sheet) as a, Image.open(second) as b, Image.open(third) as c:
        sizes = [a.size, b.size, c.size]
        def apart(one, two):
            return one.size == two.size and int(np.abs(np.asarray(one.convert("RGB")).astype(int) - np.asarray(two.convert("RGB")).astype(int)).max())
        first, equal = apart(a, b), apart(b, c)
    twice = parts.load(WORK / "sample_c_back_twice")
    drift = [f"{p['id']} {n}: {q['views'][n]['size']} -> {v['size']}" for p, q in zip(twice["parts"], back["parts"]) for n, v in p["views"].items()
             if v["size"] != q["views"][n]["size"]]
    scores["recompose_stable"] = {"sheet_sizes": sizes, "largest_pixel_difference_1st_2nd": first, "largest_pixel_difference_2nd_3rd": equal,
                                  "pictures_changed_size": drift}
    report.append(f"{'compose again, twice':<30} sheet sizes {sizes}, largest pixel difference (0-255; False = other size) 1st-2nd sheet: {first}, "
                  f"2nd-3rd: {equal}, pictures that changed size between 2nd and 3rd: {len(drift)}")

    # A part switched off must survive "compose, then read the sheet back into the same folder".
    folder = clean(WORK / "check_use_false")
    shutil.copytree(WORK / "sample_c" / "parts", folder / "parts")
    data = parts.load(folder)
    for part in data["parts"]:
        if part["id"] in ("03", "09"):
            part["use"] = False
    parts.save(folder, data)
    own = parts.compose(folder, log=quiet)
    parts.read_sheet(own, folder, log=quiet)
    after = parts.load(folder)
    kept = [p["id"] for p in after["parts"] if (folder / "parts" / p["folder"]).is_dir()]
    with Image.open(folder / "parts" / "reference.png") as now, Image.open(WORK / "sample_c" / "parts" / "reference.png") as before:
        reference_kept = now.size == before.size
    scores["use_false_round_trip"] = {"parts_after": len(after["parts"]), "folders": len(kept), "still_off": [p["id"] for p in after["parts"] if not p["use"]],
                                      "backup": [f.name for f in folder.glob("parts_old_*")], "reference_kept": reference_kept}
    report.append(f"{'use:false through a sheet':<30} parts {len(after['parts'])}/13, folders {len(kept)}/13, off {scores['use_false_round_trip']['still_off']}, "
                  f"backup folders {len(scores['use_false_round_trip']['backup'])}, reference.png kept at full size: {reference_kept}")

    # Sheets whose embedded text was tampered with. None may write outside the folder or raise anything but RuntimeError.
    area = clean(WORK / "check_tampered")
    area.mkdir(parents=True)

    def escape(stored):
        stored["parts"]["parts"][0]["folder"] = "..\\..\\escaped_folder"
        stored["parts"]["parts"][0]["views"]["front"]["file"] = "..\\escaped.png"

    def bad_mask(stored):
        stored["layout"]["views"][stored["parts"]["parts"][0]["id"]]["front"]["alpha"] = "AAAA"

    def twice_id(stored):
        stored["parts"]["parts"][1]["id"] = stored["parts"]["parts"][0]["id"]

    def red_patch(image):
        image.paste((255, 0, 0), (int(image.width * 0.3), int(image.height * 0.2), int(image.width * 0.4), int(image.height * 0.4)))

    cases = {"path_escape": {"change": escape}, "mask_not_a_png": {"change": bad_mask}, "duplicate_id": {"change": twice_id},
             "painted_over": {"paint": red_patch}, "flipped": {"flip": True}}
    scores["tampered_chunk"] = {}
    for name, how in cases.items():
        file = with_chunk(sheet, area / f"{name}.png", **how)
        try:
            parts.read_sheet(file, area / name / "sheet", log=quiet)
            got = parts.load(area / name / "sheet")
            outcome = "taken from the embedded text" if got["reading"].get("embedded") else f"read as a picture ({len(got['parts'])} parts)"
        except RuntimeError as error:
            outcome = f"RuntimeError: {error}"
        except Exception as error:  # noqa: BLE001 - the point of the check
            outcome = f"CRASH {type(error).__name__}: {error}"
        outside = [str(f.relative_to(area)) for f in area.rglob("*escaped*")]
        scores["tampered_chunk"][name] = {"outcome": outcome, "written_outside": outside}
        report.append(f"{'tampered: ' + name:<30} {outcome}" + (f"  WRITTEN OUTSIDE: {outside}" if outside else ""))


def check_synthetic(scores: dict, report: list) -> None:
    for name, (spec, title, options, how) in synthetic_specs().items():
        folder = WORK / f"syn_{name}"
        truth = make_parts(folder, WORK / "sample_c" / "parts", spec, title, options.get("illustration", True))
        sheet = parts.compose(folder, log=quiet, **options)
        handed = spoil(sheet, folder / "handed_over", how)
        scale = how.get("scale") or 1.0
        where = {number: {view: [v * scale for v in box] for view, box in views.items()} for number, views in parts.drawn_places(sheet).items()}
        scores[name] = read_scored(handed, WORK / f"syn_{name}_read", truth, where)
        if "failed" not in scores[name]:
            got = parts.load(WORK / f"syn_{name}_read")
            kinds = {p["id"]: p["kind"] for p in got["parts"]}
            wrong = [f"{p['id']} {p['name_ko']}: {kinds.get(p['id'])} (정답 {p['kind']})" for p in truth["parts"] if kinds.get(p["id"]) != p["kind"]]
            scores[name]["kinds"] = (len(truth["parts"]) - len(wrong), len(truth["parts"]))
            scores[name]["misses"] += ["종류 " + w for w in wrong]
        with Image.open(handed) as image:
            size = image.size
        report.append(line(f"{name} {size[0]}x{size[1]}", scores[name], scores[name].get("seconds")))


def check_drawn(scores: dict, report: list) -> None:
    source = WORK / "sample_c" / "parts"
    area = WORK / "drawn"

    def cut(word, view="front", height=210):
        return drawn.cutout(source, word, view, height)

    white = [
        {"name": "白いシャツ", "rows": [[("front", drawn.shirt(), "正面", False), ("back", drawn.shirt(seam=False), "背面（推定）", True)]]},
        {"name": "白いスカート", "rows": [[("front", drawn.skirt(), "", False)]]},
        {"name": "グレーのベスト", "rows": [[("front", drawn.shirt(fill=(236, 237, 240), outline=None, seam=False), "", False)]]},
        {"name": "白いコート", "rows": [[("front", drawn.shirt(seam=False, shade=True), "", False)]], "notes": [("裾の陰は推定", True)]},
        {"name": "グレーのスカート", "rows": [[("front", drawn.skirt(fill=(236, 237, 240), outline=(150, 152, 160)), "", False)]]},
        {"name": "スカーフ", "rows": [[("front", cut("scarf"), "", False)]], "notes": [("襟に隠れる部分は推定", True)]},
    ]
    two_rows = [
        {"name": "セーラーカラーのボレロ", "rows": [[("front", cut("bolero"), "正面", False), ("back", cut("bolero", "back"), "背面（推定）", True)],
                                          [("side", cut("bolero", "side"), "側面（推定）", True)]]},
        {"name": "黒のワンピース水着", "rows": [[("front", cut("swimsuit"), "正面", False)], [("back", cut("swimsuit", "back"), "背面", False)]],
         "notes": [("背中の開きは推定", True)]},
        {"name": "ショートブーツ", "rows": [[("front", cut("boots", height=190), "正面", False), ("side", cut("boots", "side", 190), "側面（推定）", True)]]},
    ]
    one_row = [
        {"name": "セーラーカラーのボレロ", "rows": [[("front", cut("bolero", height=280), "正面", False), ("back", cut("bolero", "back", 280), "背面（推定）", True)]]},
        {"name": "黒のワンピース水着", "rows": [[("front", cut("swimsuit", height=280), "正面", False), ("back", cut("swimsuit", "back", 280), "背面", False)]],
         "notes": [("背中の開きは推定", True)]},
        {"name": "二段フリル", "rows": [[("front", cut("frill", height=70), "", False, 2)]], "notes": [("左右同型", False)]},
    ]
    one_row_ko = [
        {"name": "스카프", "rows": [[("front", cut("scarf"), "", False)]], "notes": [("깃에 가려진 부분은 추정", True)]},
        {"name": "하프 장갑", "rows": [[("front", cut("gloves", height=110), "", False, 2)]]},
        {"name": "쇼트 부츠", "rows": [[("front", cut("boots", height=220), "정면", False), ("side", cut("boots", "side", 220), "측면(추정)", True)]]},
    ]
    hand = {
        "white_outlines": (white, (1700, 1000), 3, {}),
        "two_rows": (two_rows, (1700, 860), 3, {}),
        "frame14_margin": (two_rows, (1700, 860), 3, {"frame": (14, (20, 20, 20)), "margin": (30, (18, 18, 22))}),
        "short_wide_title": (one_row, (2100, 706), 3, {"title_size": 54}),
        "short_wide_title_ko": (one_row_ko, (1632, 660), 3, {"title_size": 54, "korean": True}),
    }
    for name, (panels, size, cols, options) in hand.items():
        made = drawn.draw_sheet(area / f"{name}.png", panels, size, cols, "테스트 의상 분해도" if options.get("korean") else "テスト衣装 分解図", **options)
        reference = [(number, next(iter(views.values()))) for number, views in made["places"].items()]
        for use_ocr in (True, False):
            key = f"drawn_{name}" + ("" if use_ocr else "_no_ocr")
            folder = area / (name + ("" if use_ocr else "_no_ocr"))
            scores[key] = read_scored(area / f"{name}.png", folder, {"parts": made["parts"]}, made["places"], use_ocr, reference=None if use_ocr else reference)
            text = line(f"drawn {name}" + ("" if use_ocr else " (no OCR)"), scores[key], scores[key].get("seconds"))
            if name == "white_outlines" and "failed" not in scores[key]:
                listed = parts.load(folder)["parts"]
                # without OCR the parts are numbered in the order on the sheet, which is the order they were drawn in
                got = {p["id"]: p for p in listed} if use_ocr else {f"{index:02d}": p for index, p in enumerate(listed, start=1)}
                body = {f"{number} {view}": round(drawn.body_kept(folder / "parts", got[number], view, solid), 3)
                        for (number, view), solid in made["solid"].items() if number in got and number != "06"}
                scores[key]["body_kept"] = body
                text += f"\n{'':<30}   body of the garment kept opaque (1.0 = all): {body}"
            report.append(text)


def check_composer(scores: dict, report: list) -> None:
    example = {p["id"]: p for p in parts.load(WORK / "sample_c")["parts"]}
    # 24 parts with several views and notes: used to fall through to the smallest zoom (thumbnails on a tall sheet).
    folder = clean(WORK / "compose_24parts")
    (folder / "parts").mkdir(parents=True)
    many = {"version": 1, "title": "24 파츠 시험", "source": {"kind": "illustration", "file": "synthetic"}, "parts": []}
    for index in range(24):
        origin = example[("01", "02", "07", "06", "04")[index % 5]]
        number = f"{index + 1:02d}"
        entry = copy.deepcopy(origin)
        entry.update({"id": number, "folder": f"{number}_{origin['folder'][3:]}",
                      "notes": [{"text": "칼라에 가려진 부분은 추정", "guessed": True}, {"text": "좌우 같은 모양", "guessed": False}]})
        shutil.copytree(WORK / "sample_c" / "parts" / origin["folder"], folder / "parts" / entry["folder"])
        many["parts"].append(entry)
    parts.save(folder, many)
    made_sheet = parts.compose(folder, log=quiet)
    places = parts.drawn_places(made_sheet)
    with Image.open(made_sheet) as image:
        size = image.size
    widest = places["01"]["front"][2] - places["01"]["front"][0]
    scores["compose_24parts"] = {"sheet": size, "bolero_front_width": widest, "share_of_sheet_width": round(widest / size[0], 3)}
    report.append(f"{'compose 24 parts':<30} sheet {size[0]}x{size[1]}, bolero front drawn {widest}px wide ({100 * widest / size[0]:.1f}% of the width)")

    # One 40 px thumbnail among normal cut-outs without "scale": used to shrink every part.
    sizes = {}
    for label, small in (("without", False), ("with", True)):
        folder = clean(WORK / f"compose_thumbnail_{label}")
        (folder / "parts").mkdir(parents=True)
        few = {"version": 1, "title": "썸네일 시험", "source": {"kind": "illustration", "file": "synthetic"}, "parts": []}
        for number in ("01", "02", "04", "06", "07"):
            entry = copy.deepcopy(example[number])
            entry.pop("scale", None)
            shutil.copytree(WORK / "sample_c" / "parts" / entry["folder"], folder / "parts" / entry["folder"])
            few["parts"].append(entry)
        if small:
            (folder / "parts" / "20_button").mkdir()
            Image.open(WORK / "sample_c" / "parts" / example["09"]["folder"] / "front.png").convert("RGBA").resize((40, 40), Image.LANCZOS) \
                .save(folder / "parts" / "20_button" / "front.png")
            few["parts"].append({"id": "20", "folder": "20_button", "name": "단추", "name_ko": "단추", "kind": "accessory",
                                 "views": {"front": {"file": "front.png", "guessed": False, "count": 1, "caption": ""}}, "notes": [], "use": True})
        parts.save(folder, few)
        places = parts.drawn_places(parts.compose(folder, log=quiet))
        sizes[label] = places["01"]["front"][2] - places["01"]["front"][0]
    scores["compose_thumbnail"] = sizes
    report.append(f"{'compose with a 40px picture':<30} bolero front {sizes['without']}px wide without it, {sizes['with']}px with it")

    # A parts.json with the slips a hand makes: each must give one sentence (RuntimeError) or be taken as meant.
    good = parts.load(WORK / "sample_c")
    good.pop("reading", None)

    def edited(change):
        def make():
            data = copy.deepcopy(good)
            change(data)
            return json.dumps(data, ensure_ascii=False).encode("utf-8")
        return make

    slips = {
        "utf-8 with BOM": lambda: b"\xef\xbb\xbf" + json.dumps(good, ensure_ascii=False).encode("utf-8"),
        "saved as cp949": lambda: json.dumps({"version": 1, "title": "시미코 분해도", "parts": []}, ensure_ascii=False).encode("cp949"),
        "root is a list": lambda: b"[]",
        "a part is a string": edited(lambda d: d["parts"].__setitem__(3, "04")),
        "views is a list": edited(lambda d: d["parts"][3].__setitem__("views", [])),
        "view without file": edited(lambda d: d["parts"][0]["views"]["back"].pop("file")),
        "view written as a file name": edited(lambda d: d["parts"][0]["views"].__setitem__("back", "back.png")),
        "view renamed to left": edited(lambda d: d["parts"][0]["views"].__setitem__("left", d["parts"][0]["views"].pop("side"))),
        "id as number 1": edited(lambda d: d["parts"][0].__setitem__("id", 1)),
        "duplicate id": edited(lambda d: d["parts"][2].__setitem__("id", "02")),
        "kind typo tops": edited(lambda d: d["parts"][0].__setitem__("kind", "tops")),
        "scale as text": edited(lambda d: d["parts"][0].__setitem__("scale", "big")),
        "use as text": edited(lambda d: d["parts"][0].__setitem__("use", "false")),
        "notes as plain strings": edited(lambda d: d["parts"][1].__setitem__("notes", ["背中の開きは推定"])),
        "version 2": edited(lambda d: d.__setitem__("version", 2)),
        "folder leads outside": edited(lambda d: d["parts"][0].__setitem__("folder", "..\\outside")),
    }
    folder = clean(WORK / "check_hand_edits")
    shutil.copytree(WORK / "sample_c" / "parts", folder / "parts")
    outcomes = {}
    for name, make in slips.items():
        (folder / "parts" / "parts.json").write_bytes(make())
        try:
            parts.compose(folder, log=quiet, out=folder / "out.png")
            outcomes[name] = "accepted"
        except RuntimeError as error:
            outcomes[name] = "RuntimeError: " + str(error).split("parts.json", 1)[-1][:110]
        except Exception as error:  # noqa: BLE001 - the point of the check
            outcomes[name] = f"CRASH {type(error).__name__}: {error}"
    scores["hand_edits"] = outcomes
    crashes = [name for name, outcome in outcomes.items() if outcome.startswith("CRASH")]
    report.append(f"{'hand-edited parts.json':<30} {len(outcomes)} slips: {sum(o == 'accepted' for o in outcomes.values())} taken as meant, "
                  f"{sum(o.startswith('RuntimeError') for o in outcomes.values())} refused with a sentence, {len(crashes)} tracebacks {crashes or ''}")


def main() -> int:
    picture = Path(sys.argv[1]) if len(sys.argv) > 1 else EXAMPLE
    WORK.mkdir(parents=True, exist_ok=True)
    scores, report = {}, []
    print(f"== 1. the example: {picture}")
    check_example(picture, scores, report)
    cutouts_sheet(WORK / "sample_c" / "parts", WORK / "sample_c" / "cutouts_dark_grey.png")
    print("== 2. compose it again and read that back")
    check_round_trips(scores, report)
    print("== 3. synthetic sheets")
    check_synthetic(scores, report)
    print("== 4. sheets drawn by hand (not by the composer)")
    check_drawn(scores, report)
    print("== 5. the composer and hand-edited files")
    check_composer(scores, report)
    print()
    print("\n".join(report))
    (WORK / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nscores: {WORK / 'scores.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
