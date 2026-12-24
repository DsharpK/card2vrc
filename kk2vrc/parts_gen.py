r"""An illustration -> the outfit taken apart, drawn on the body template by FLUX.2 klein (klein.py).

    illustration ──tagger──> parts_plan.json   (the list of parts; the user may correct it)
                 ──Qwen2.5-VL─>   the same, with what the tagger cannot say: colours, cuffs, lengths, one-sided
                                  pieces, a ribbon at the neck (`describe`; parts_plan.tagger.json = before it)
                 ──klein──>  turnaround.png    (the whole outfit on the three-view body template)
                 ──klein──>  parts\NN_slug\on_body.png          one part alone on the three mannequins
                             parts\NN_slug\layer_<view>.png     the same with the mannequin taken away (RGBA,
                                                                still registered to template\body_<view>.png)
                             parts\NN_slug\front|side|back.png  the same trimmed, for the breakdown sheet
                             parts\parts.json                   the format of parts.py
                 ──────────> parts_overview.jpg                 everything at a glance, shifts written on

WHY ON THE MANNEQUIN. klein draws a part "alone, as a product picture" as a generic garment of that kind, and it
cannot draw a whole breakdown sheet (work\klein_spike). What it does well is dress the grey body template: so
every part is drawn worn by the template's three mannequins, and the part-alone pictures of the breakdown
sheet are those pictures minus the mannequin (klein.cut_layer). They stay registered to the template, which
is what the 3D step needs.

WHY A COLOURED MANNEQUIN. White and light grey cloth cannot be told from a light grey body on white: the layer
cut from such a picture has holes where a white shirt was. klein is therefore shown the template in a key
colour the outfit does not have (klein.keyed; magenta or green, chosen from the illustration, "key" in the
plan), and the cloth is whatever is not of that colour (klein.cut_keyed). on_body.png and turnaround.png are
those pictures with the mannequin made grey again; the *_key.png beside them are what klein drew.

WHY MEASURED. klein has no depth control; only the reference picture holds the body in place, and in about
one picture of three it moves the figures by some pixels or redraws them darker. Every picture is therefore
measured against the template (klein.measure_shift, klein.mannequin_kept) and drawn again with another seed
until it passes or the tries are used up; the best one is kept and its numbers are written beside it.

THE LIST OF PARTS comes from the tagger of sheet_gen.py (no cloud model): a flat bag of Danbooru tags. The
rules that turn it into parts are in `plan`; they are sober on purpose (see there what they cannot know).
When the model file is there, a local vision-language model (qwen.py, Qwen2.5-VL 7B) then looks at close-ups
of the illustration and answers narrow questions about the parts the tagger named (section 1b, `describe`):
of 43 facts a person would correct in the three test outfits the tagger alone has 19.5 right, with the
describer 29.5 (work\parts_v3\NOTES.md). It is an extra: without the model, or when it fails, the tagger's
plan is the plan; plan key "describe": false or settings sheet_generator "describe": false turn it off.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import klein, parts, sheet_gen

PLAN_FILE = "parts_plan.json"
VIEWS = ("front", "left", "back")                    # as they stand in the three-view template
PART_VIEW = {"front": "front", "left": "side", "back": "back"}      # the view names of parts.py

# ---------------------------------------------------------------------------------------------------------
# 1. The list of parts from tags

COLOURS = sheet_gen.COLOURS + ("silver", "gold", "blonde", "beige", "navy")
COLOUR_KO = {"black": "검은", "white": "흰", "blue": "파란", "red": "빨간", "pink": "분홍", "purple": "보라", "green": "초록", "yellow": "노란",
             "orange": "주황", "brown": "갈색", "grey": "회색", "aqua": "청록", "silver": "은색", "gold": "금색", "blonde": "금발", "beige": "베이지",
             "navy": "남색"}

# A garment the rules know: key, kind (parts.KINDS), layer (1 = on the skin ... 6 = outermost; the order the 3D
# step can stack them in), built into 3D, Korean name, folder slug, and the tag words that name it. A tag names a
# garment when it IS one of the words or ENDS with one ("black thighhighs"); what stands before is colour and
# description. Each word: (tag word, English noun, adjective it lends when another word of the garment gives the
# noun). The first word found with the most support gives the noun.
_GARMENTS = [
    ("scarf", "neckwear", 6, True, "스카프", "scarf", [("neckerchief", "neckerchief", None), ("scarf", "scarf", None), ("muffler", "scarf", None)]),
    ("necktie", "neckwear", 6, True, "넥타이", "necktie", [("necktie", "necktie", None), ("bowtie", "bow tie", None), ("bow tie", "bow tie", None),
                                                          ("neck ribbon", "neck ribbon", None), ("ascot", "ascot", None)]),
    ("collar", "neckwear", 6, True, "초커", "choker", [("choker", "choker", None), ("collar", "collar", None), ("necklace", "necklace", None),
                                                     ("pendant", "pendant necklace", None)]),
    ("outer", "top", 5, True, "재킷", "jacket", [("jacket", "jacket", None), ("blazer", "blazer", None), ("coat", "coat", None), ("cardigan", "cardigan", None),
                                                ("hoodie", "hoodie", None), ("bolero", "bolero jacket", None), ("shrug", "shrug jacket", None),
                                                ("capelet", "capelet", None), ("cape", "cape", None), ("cloak", "cloak", None), ("vest", "vest", None),
                                                ("haori", "haori jacket", None)]),
    ("inner", "top", 3, True, "상의", "top", [("shirt", "shirt", None), ("blouse", "blouse", None), ("sweater", "sweater", None), ("serafuku", "sailor uniform top", None),
                                             ("camisole", "camisole", None), ("tank top", "tank top", None), ("tube top", "tube top", None),
                                             ("bustier", "bustier", None), ("corset", "corset", None), ("bikini top", "bikini top", None),
                                             ("crop top", "crop top", "cropped"), ("sarashi", "chest wrap", None)]),
    ("bodysuit", "bodysuit", 1, True, "레오타드", "leotard", [("leotard", "leotard", None), ("one-piece swimsuit", "one-piece swimsuit", None),
                                                           ("swimsuit", "swimsuit", None), ("bodysuit", "bodysuit", None), ("playboy bunny", "bunny suit", None),
                                                           ("bodystocking", "bodystocking", None)]),
    ("dress", "dress", 3, True, "원피스", "dress", [("dress", "dress", None), ("kimono", "kimono", "kimono-style"), ("yukata", "yukata", "kimono-style"),
                                                  ("china dress", "china dress", None), ("robe", "robe", None), ("apron", "apron", None)]),
    ("skirt", "skirt", 3, True, "스커트", "skirt", [("skirt", "skirt", None), ("miniskirt", "miniskirt", "mini")]),
    ("bottom", "bottom", 3, True, "바지", "pants", [("short shorts", "short shorts", None), ("bike shorts", "bike shorts", None), ("shorts", "shorts", None),
                                                  ("pants", "pants", None), ("bloomers", "bloomers", None), ("hakama", "hakama", None),
                                                  ("panties", "panties", None), ("bikini bottom", "bikini bottom", None)]),
    ("sleeves", "gloves", 5, True, "소매", "sleeves", [("detached sleeves", "detached sleeves", None), ("arm warmers", "arm warmers", None)]),
    # (gloves 4, not 5: a glove goes under a jacket's cuff - on top of it a long glove hid the white cuffs in 3D)
    ("gloves", "gloves", 4, True, "장갑", "gloves", [("gloves", "gloves", None), ("glove", "gloves", None), ("bridal gauntlets", "bridal gauntlets", None),
                                                   ("gauntlets", "gauntlets", None), ("mittens", "mittens", None), ("kote", "arm guards", None),
                                                   ("arm guards", "arm guards", None)]),
    ("bandage", "gloves", 5, True, "팔 붕대", "arm_bandages", [("bandaged arm", "arm bandages", None), ("bandaged hand", "hand bandages", None),
                                                             ("bandages", "bandages", None)]),
    ("legwear", "legwear", 2, True, "양말", "socks", [("thighhighs", "thigh-high stockings", "thigh-high"), ("thighhigh", "thigh-high stocking", "thigh-high"),
                                                    ("pantyhose", "pantyhose", None), ("kneehighs", "knee-high socks", "knee-high"),
                                                    ("kneehigh", "knee-high sock", "knee-high"), ("stockings", "stockings", None),
                                                    ("leggings", "leggings", None), ("tights", "tights", None), ("socks", "socks", None), ("sock", "sock", None),
                                                    ("legwear", "legwear", None)]),
    ("footwear", "footwear", 3, True, "신발", "shoes", [("boots", "boots", None), ("sandals", "sandals", None), ("loafers", "loafers", None),
                                                      ("sneakers", "sneakers", None), ("pumps", "pumps", None), ("mary janes", "mary jane shoes", None),
                                                      ("geta", "geta sandals", None), ("zouri", "zori sandals", None), ("slippers", "slippers", None),
                                                      ("high heels", "high heels", "high-heeled"), ("shoes", "shoes", None), ("footwear", "shoes", None)]),
    ("frill", "frill", 6, True, "프릴", "frill", [("frills", "frills", None)]),
    ("belt", "accessory", 6, True, "벨트", "belt", [("obi", "obi sash", None), ("sash", "sash", None), ("belt", "belt", None)]),
    ("garter", "legwear", 2, True, "가터", "garter", [("garter straps", "garter straps", None), ("garter belt", "garter belt", None)]),
    ("thigh_strap", "accessory", 6, True, "허벅지 끈", "thigh_strap", [("thigh strap", "thigh strap", None), ("leg garter", "leg garter", None),
                                                                   ("thighlet", "thigh band", None), ("leg ribbon", "leg ribbon", None)]),
    ("suspenders", "accessory", 6, True, "멜빵", "suspenders", [("suspenders", "suspenders", None)]),
    ("armwear", "accessory", 6, True, "팔 장식", "arm_band", [("armband", "armband", None), ("armlet", "armlet", None), ("bracelet", "bracelet", None),
                                                            ("wristband", "wristband", None), ("wrist cuffs", "wrist cuffs", None), ("arm garter", "arm garter", None)]),
    ("ribbon", "accessory", 6, True, "리본", "ribbon", [("ribbon", "ribbon", None), ("bow", "bow", None)]),
    # Listed, not built into 3D for now.
    ("hair", "hair", 9, False, "머리", "hair", [("twin braids", "hair in two long braids", "in two braids"), ("braid", "braided hair", "braided"),
                                              ("low twintails", "hair in low twintails", "in low twintails"), ("twintails", "hair in twintails", "in twintails"),
                                              ("ponytail", "ponytail hair", "in a ponytail"), ("ahoge", "hair", None), ("hair", "hair", None)]),
    ("hair_ornament", "accessory", 9, False, "머리 장식", "hair_ornament", [("hair ornament", "hair ornament", None), ("hair bow", "hair bow", None),
                                                                        ("hair ribbon", "hair ribbon", None), ("hair flower", "hair flower", None),
                                                                        ("hairband", "hairband", None), ("hairclip", "hair clip", None),
                                                                        ("hairpin", "hairpin", None), ("hair scrunchie", "hair scrunchie", None)]),
    ("headwear", "headwear", 9, False, "머리에 쓰는 것", "headwear", [("halo", "halo", None), ("hat", "hat", None), ("beret", "beret", None), ("cap", "cap", None),
                                                                  ("crown", "crown", None), ("tiara", "tiara", None), ("headdress", "headdress", None),
                                                                  ("veil", "veil", None), ("headband", "headband", None), ("maid headdress", "maid headdress", None),
                                                                  ("mask", "mask", None)]),
    ("eyewear", "eyewear", 9, False, "안경", "glasses", [("glasses", "glasses", None), ("eyewear", "glasses", None), ("sunglasses", "sunglasses", None),
                                                       ("goggles", "goggles", None), ("eyepatch", "eyepatch", None), ("monocle", "monocle", None)]),
    ("ears_tail", "other", 9, False, "동물 귀·꼬리", "ears_tail", [("animal ears", "animal ears", None), ("cat ears", "cat ears", None), ("fox ears", "fox ears", None),
                                                              ("dog ears", "dog ears", None), ("rabbit ears", "rabbit ears", None), ("tail", "tail", None),
                                                              ("horns", "horns", None), ("wings", "wings", None)]),
    ("earrings", "accessory", 9, False, "귀걸이", "earrings", [("earrings", "earrings", None), ("earring", "earring", None)]),
    ("prop", "prop", 9, False, "소품", "prop", [("katana", "katana", None), ("sword", "sword", None), ("sheath", "sheath", None), ("scabbard", "sheath", None),
                                              ("wand", "wand", None), ("staff", "staff", None), ("riding crop", "riding crop", None), ("pointer", "pointer", None),
                                              ("hand fan", "hand fan", None), ("gun", "gun", None), ("umbrella", "umbrella", None), ("bag", "bag", None),
                                              ("book", "book", None), ("weapon", "weapon", None), ("knife", "knife", None), ("kunai", "kunai", None)]),
]
_BY_KEY = {row[0]: row for row in _GARMENTS}
_ORDER = ["scarf", "necktie", "collar", "outer", "inner", "bodysuit", "dress", "skirt", "bottom", "sleeves", "gloves", "bandage", "armwear", "belt",
          "suspenders", "ribbon", "frill", "garter", "thigh_strap", "legwear", "footwear", "hair", "hair_ornament", "headwear", "eyewear", "earrings",
          "ears_tail", "prop"]      # top to bottom, as a person lists an outfit; what is not built last

# What stands before the garment word in a tag -> the English adjective (None: says nothing about the garment).
_ADJECTIVES = {"highleg": "high-leg", "high heel": "high-heeled", "thigh": "thigh-high", "knee": "knee-high", "ankle": "ankle", "cropped": "cropped",
               "frilled": "frilled", "pleated": "pleated", "fishnet": "fishnet", "print": "patterned", "floral print": "floral-print", "striped": "striped",
               "sleeveless": "sleeveless", "short": "short", "long": "long", "half": "half", "elbow": "elbow-length", "open": "open", "sailor": "sailor",
               "lace": "lace", "lace-trimmed": "lace-trimmed", "fur-trimmed": "fur-trimmed", "plaid": "plaid", "see-through": "see-through",
               "layered": "layered", "strapless": "strapless", "off-shoulder": "off-shoulder", "backless": "backless", "hooded": "hooded",
               "fingerless": "fingerless", "lolita": "lolita", "school": "school", "micro": "micro", "torn": "torn", "single": None, "holding": None,
               "sheathed": None, "unworn": None, "adjusting": None, "mismatched": None, "asymmetrical": None, "uneven": None, "low": None, "twin": None,
               "very long": "very long", "medium": "medium-length", "floating": None, "suspender": None, "hair": None, "animal": None, "cat": "cat",
               "fox": "fox", "dog": "dog", "rabbit": "rabbit", "bandaged": None, "detached": None}
_ADJECTIVE_KO = {"high-leg": "하이레그", "high-heeled": "하이힐", "thigh-high": "니삭스", "knee-high": "무릎", "ankle": "앵클", "cropped": "크롭", "frilled": "프릴",
                 "pleated": "주름", "fishnet": "망사", "see-through": "시스루", "sleeveless": "민소매", "kimono-style": "기모노풍", "half": "하프", "striped": "줄무늬",
                 "floral-print": "꽃무늬", "short": "짧은", "long": "긴"}
_NOUN_KO = {"neckerchief": "네커치프", "scarf": "스카프", "necktie": "넥타이", "bow tie": "나비넥타이", "neck ribbon": "목 리본", "choker": "초커", "collar": "목 칼라",
            "necklace": "목걸이", "jacket": "재킷", "blazer": "블레이저", "coat": "코트", "cardigan": "가디건", "hoodie": "후드", "bolero jacket": "볼레로",
            "shrug jacket": "슈러그 재킷", "cape": "망토", "capelet": "케이프", "cloak": "망토", "vest": "조끼", "shirt": "셔츠", "blouse": "블라우스",
            "sweater": "스웨터", "crop top": "크롭 톱", "leotard": "레오타드", "swimsuit": "수영복", "one-piece swimsuit": "원피스 수영복", "bodysuit": "바디슈트",
            "dress": "원피스", "kimono": "기모노", "yukata": "유카타", "skirt": "스커트", "miniskirt": "미니스커트", "shorts": "반바지", "pants": "바지",
            "detached sleeves": "분리형 소매", "arm warmers": "암 워머", "gloves": "장갑", "bridal gauntlets": "손등 장갑", "arm bandages": "팔 붕대",
            "bandages": "붕대", "thigh-high stockings": "니삭스", "knee-high socks": "무릎 양말", "socks": "양말", "pantyhose": "팬티스타킹",
            "stockings": "스타킹", "mismatched legwear": "짝짝이 양말", "boots": "부츠", "sandals": "샌들", "shoes": "신발", "high heels": "하이힐", "frills": "프릴",
            "belt": "벨트", "sash": "허리띠", "obi sash": "오비", "garter straps": "가터 끈", "thigh strap": "허벅지 끈", "suspenders": "멜빵", "ribbon": "리본",
            "bow": "리본", "hair": "머리", "halo": "헤일로", "glasses": "안경", "hat": "모자"}

# Tags that describe without naming a garment -> (adjective or None, "with ..." words or None, the garments it may
# belong to: first for a tag seen only in the upper looks, then only in the lower looks, then anywhere).
_ATTRIBUTES = {
    "floral print": ("floral-print", None, ("dress", "inner", "outer"), ("dress", "skirt", "legwear"), ("dress", "skirt", "inner", "outer")),
    "cherry blossom print": ("floral-print", None, ("dress", "inner"), ("dress", "skirt"), ("dress", "skirt", "inner")),
    "see-through": ("see-through", None, ("sleeves", "inner", "outer", "dress"), ("skirt", "dress", "legwear"), ("sleeves", "inner", "dress", "outer")),
    "see-through sleeves": ("see-through", None, ("sleeves", "inner", "dress"), (), ("sleeves", "inner", "dress")),
    "sleeveless": ("sleeveless", None, ("dress", "inner"), (), ("dress", "inner")),
    "long sleeves": ("long-sleeved", None, ("outer", "inner", "dress"), (), ("outer", "inner", "dress")),
    "short sleeves": ("short-sleeved", None, ("outer", "inner", "dress"), (), ("outer", "inner", "dress")),
    "puffy sleeves": ("puffy-sleeved", None, ("outer", "inner", "dress"), (), ("outer", "inner", "dress")),
    "highleg": ("high-leg", None, (), ("bodysuit", "bottom"), ("bodysuit", "bottom")),
    "fishnets": ("fishnet", None, (), ("legwear",), ("legwear",)),
    "fishnets (upper)": (None, "fishnet panel", ("inner", "dress", "bodysuit"), (), ()),
    "sailor collar": (None, "sailor collar", ("outer", "inner", "dress"), (), ("outer", "inner", "dress")),
    "pelvic curtain": (None, "pelvic curtain panels", (), ("dress", "skirt", "bodysuit"), ("dress", "skirt", "bodysuit")),
    "side slit": (None, "side slits", (), ("dress", "skirt"), ("dress", "skirt")),
    "underboob cutout": (None, "underboob cutout", ("dress", "inner", "bodysuit"), (), ("dress", "inner", "bodysuit")),
    "cleavage cutout": (None, "cleavage cutout", ("dress", "inner", "bodysuit"), (), ("dress", "inner", "bodysuit")),
    "japanese clothes": ("japanese-style", None, ("dress", "inner", "outer"), ("dress", "skirt"), ("dress", "inner", "outer")),
    "chinese clothes": ("chinese-style", None, ("dress", "inner", "outer"), ("dress", "skirt"), ("dress", "inner", "outer")),
    "buckle": (None, "buckle", ("belt", "collar"), ("belt", "footwear"), ("belt", "footwear")),
    "rope": ("rope", None, (), ("thigh_strap", "belt"), ("thigh_strap", "belt")),
    "shimenawa": ("rope", None, (), ("thigh_strap", "belt"), ("thigh_strap", "belt")),
    "kouhaku nawa": ("red-and-white rope", None, (), ("thigh_strap", "belt"), ("thigh_strap", "belt")),
    "midriff": ("cropped", None, ("inner",), (), ("inner",)),
}
_UPPER_LOOKS = {"upper", "chest", "neck", "waist"}
_LOWER_LOOKS = {"lower", "hips", "legs", "skirt", "thighs", "feet"}
# A small garment that is part of a larger one when that is there: (small, the larger ones in order, "with ..." words).
_FOLDS = [("belt", ("dress", "skirt", "bottom"), None), ("suspenders", ("skirt", "bottom"), None), ("garter", ("legwear",), None)]


def _read_tag(tag: str) -> tuple[str, str, str] | None:
    """(garment key, the tag word that named it, what stood before it) for a tag that names a garment."""
    tag = re.sub(r"\s*\(.*?\)", "", tag.lower()).strip()
    if _attribute(tag) or " under " in tag or tag.startswith("unworn "):      # "thighhighs under boots" names no boots of its own
        return None
    best = None
    for key, _, _, _, _, _, words in _GARMENTS:
        for word, _, _ in words:
            if tag == word or tag.endswith(" " + word):
                if best is None or len(word) > len(best[1]):
                    best = (key, word, tag[: len(tag) - len(word)].strip())
    return best


def _attribute(tag: str) -> str | None:
    """The describing tag a tag is ("blue sailor collar" is "sailor collar"), or None."""
    if tag in _ATTRIBUTES:
        return tag
    for name in ("sailor collar",):
        if tag.endswith(" " + name):
            return name
    return None


def _split_before(before: str) -> tuple[list[str], list[str]]:
    """Colours and adjectives of the words standing before a garment word ("black frilled" -> black / frilled)."""
    colours, rest = [], []
    for word in before.split():
        (colours if word in COLOURS else rest).append(word)
    text = " ".join(rest)
    if not text:
        return colours, []
    if text in _ADJECTIVES:
        return colours, [_ADJECTIVES[text]] if _ADJECTIVES[text] else []
    return colours, [_ADJECTIVES.get(word, word) for word in rest if _ADJECTIVES.get(word, word)]


def read_tags(illustration, settings: dict, log=print) -> dict:
    """The tagger's reading of an illustration: {"whole": tags of the whole picture, "looks": {look: tags of a
    closer look}, "low": tags the tagger is not sure of (threshold 0.2)}. About 25 s (12 pictures on the CPU)."""
    from . import sheet_learn

    whole = sheet_gen.tags(illustration, settings, log=log)
    if not whole:
        raise RuntimeError("태거가 태그를 하나도 내지 못했습니다. config\\settings.json 의 tagger_dir 에 model.onnx 와 selected_tags.csv 가 있는지 확인하세요. "
                           f"태거 없이 하려면 {PLAN_FILE} 을 직접 쓰면 됩니다 (parts_gen.py 의 write_plan 참고).")
    return {"whole": whole, "looks": sheet_learn.details(illustration, "", settings, log=lambda text: None),
            "low": sheet_gen.tags(illustration, settings, threshold=0.2, log=lambda text: None),
            "colour_scores": colour_scores(illustration, settings)}


def colour_scores(illustration, settings: dict, least: float = 0.005) -> dict[str, float]:
    """The tagger's score of every "<colour> <garment>" tag for the whole illustration, however low: {tag: score}.

    A jacket the tagger calls only "shrug" has no colour among the tags that pass the threshold, but "blue jacket"
    at 0.03 against "black jacket" at 0.002 still says which colour it is (see _colour)."""
    import csv

    import onnxruntime

    folder = Path(settings.get("tagger_dir", ""))
    session = onnxruntime.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
    size = session.get_inputs()[0].shape[1]
    picture = Image.open(illustration).convert("RGBA")
    canvas = Image.new("RGBA", (max(picture.size),) * 2, (255, 255, 255, 255))
    canvas.alpha_composite(picture, ((canvas.width - picture.width) // 2, (canvas.height - picture.height) // 2))
    pixels = np.asarray(canvas.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.float32)[:, :, ::-1]
    scores = session.run(None, {session.get_inputs()[0].name: pixels[None]})[0][0]
    with open(folder / "selected_tags.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    out = {}
    for score, row in zip(scores, rows):
        name = row["name"].replace("_", " ")
        if row["category"] == "0" and score >= least and name.split(" ")[0] in COLOURS and " " in name:
            out[name] = round(float(score), 4)
    return out


def plan(found: dict) -> dict:
    """The tagger's reading (read_tags) -> the list of parts.

    The tags are a flat bag: nothing says which colour belongs to which garment except a tag that names both
    ("black leotard"), and nothing says where a thing is worn except the closer looks it was seen in. The rules:

      * A tag counts when the whole picture gave it (weight 3) or at least two closer looks agree on it (2).
        Tags of a single look or under the tagger's usual threshold (1) may only describe a garment that is
        already there; a garment only they name is listed under "maybe" and not drawn.
      * Tags that end with the same garment word are one part ("leotard", "black leotard", "highleg leotard"),
        and so are words for the same thing (dress / kimono; boots / footwear / high heels).
      * A colour is taken only from a tag that names the garment with it, and only when it outweighs every
        other colour given to that garment (settle_colours of sheet_gen.py: a wrong colour in the text is obeyed).
      * Describing tags ("see-through", "floral print", "sailor collar") go to the first garment of a fixed
        order that is there, the order chosen by whether the tag was seen in upper or lower looks.
      * Small things worn on a larger one are named with it and are not parts of their own: obi/sash/belt with
        the dress or skirt, garter straps with the stockings, bridal gauntlets with detached sleeves. A plain
        "ribbon"/"bow" is taken for the hair ribbon when there is one.
      * Hair, things on the head, glasses, ears and tail, props: listed with "build": false.

    What they cannot know: a colour no tag names (the jacket of a character tagged only "shrug"), which of two
    ribbons is where, whether frills are a part of their own. Such parts carry "check": true and a note."""
    whole = [tag for tag in found.get("whole", [])]
    seen_in: dict[str, set] = {}
    for look, tags_of_look in found.get("looks", {}).items():
        for tag in tags_of_look:
            seen_in.setdefault(tag, set()).add(look)
    agreed = [tag for tag, where in seen_in.items() if len(where) >= 2 and tag not in whole]
    weak = [tag for tag in list(seen_in) + list(found.get("low", [])) if tag not in whole and tag not in agreed]
    weak = list(dict.fromkeys(weak))
    weights = [(tag, 3) for tag in whole] + [(tag, 2) for tag in agreed] + [(tag, 1) for tag in weak]

    def zone(tag: str) -> int:
        """0: seen only in upper looks, 1: only in lower looks, 2: both or not in any closer look."""
        where = seen_in.get(tag, set()) - {"whole", "middle"}
        if where and where <= _UPPER_LOOKS:
            return 0
        if where and where <= _LOWER_LOOKS:
            return 1
        return 2

    garments: dict[str, dict] = {}
    maybe, used = [], set()
    faint: dict[str, dict] = {}          # per garment, the colours of tags under every threshold: {colour: best score}
    for tag, score in found.get("colour_scores", {}).items():
        read = _read_tag(tag)
        if read is None and tag.endswith(" sleeves"):      # "black sleeves": the colour of detached sleeves, when there are any
            read = ("sleeves", "sleeves", tag[: -len(" sleeves")])
        if read is not None:
            colours, _ = _split_before(read[2])
            if len(colours) == 1:
                mine = faint.setdefault(read[0], {})
                mine[colours[0]] = max(mine.get(colours[0], 0.0), score)

    def garment(key: str) -> dict:
        return garments.setdefault(key, {"words": {}, "colours": {}, "adjectives": {}, "with": [], "tags": [], "notes": [], "check": False})

    frilled_from_looks = []
    for tag, weight in weights:
        read = _read_tag(tag)
        if read is None:
            continue
        key, word, before = read
        if weight == 1 and key not in garments:
            if _BY_KEY[key][3]:
                maybe.append(tag)
            used.add(tag)
            continue
        colours, adjectives = _split_before(before)
        if "frilled" in adjectives and weight < 3:
            frilled_from_looks.append((tag, key))
        mine = garment(key)
        if weight > 1 or word in mine["words"]:      # an unsure tag may describe, but does not rename the garment
            mine["words"][word] = mine["words"].get(word, 0) + weight
        if weight == 3:
            mine["whole"] = True
        for colour in colours:
            mine["colours"][colour] = mine["colours"].get(colour, 0) + weight
        for adjective in adjectives:
            mine["adjectives"][adjective] = max(mine["adjectives"].get(adjective, 0), weight)
        if before in ("suspender",) and key in ("skirt", "bottom"):
            mine["with"].append("suspenders")
        mine["tags"].append(tag)
        used.add(tag)
    # Frills: a part of their own when the whole picture says "frills" but names no frilled garment (the frilled
    # garments that only closer looks name are then the tagger guessing what the frills belong to).
    whole_frilled = any(_read_tag(tag) and "frilled" in tag for tag in whole)
    if "frill" in garments and whole_frilled:
        garments.pop("frill")
    elif "frill" in garments:
        places = set()
        for tag, key in frilled_from_looks:
            garments[key]["adjectives"].pop("frilled", None)
            places.add(zone(tag))
        frill = garments["frill"]
        frill["place_words"] = " at the hips and thighs" if places == {1} else " at the chest and shoulders" if places == {0} else ""
        frill["check"] = True
        frill["notes"].append("프릴이 어디에 달린 것인지는 태그로 알 수 없습니다. words 를 '~에 달린 프릴' 처럼 고쳐 주세요.")
    # Describing tags.
    detached = "sleeves" in garments
    for tag, weight in weights:
        name = _attribute(tag)
        if name is None or weight < 2:
            continue
        if name == "fishnets" and zone(tag) == 0:
            name = "fishnets (upper)"           # on the chest it is an inset, not what the garment is made of
        adjective, with_words, upper, lower, anywhere = _ATTRIBUTES[name]
        if tag == "long sleeves" and detached:
            used.add(tag)                       # the long sleeves ARE the detached sleeves
            continue
        for key in (upper, lower, anywhere)[zone(tag)] or anywhere:
            if key in garments:
                if adjective:
                    garments[key]["adjectives"].setdefault(adjective, weight)
                if with_words and with_words not in garments[key]["with"]:
                    garments[key]["with"].append(with_words)
                garments[key]["tags"].append(tag)
                used.add(tag)
                break
    # Small things that go with a larger one.
    for small, larger, _ in _FOLDS:
        if small not in garments:
            continue
        for key in larger:
            if key in garments:
                piece = garments.pop(small)
                for phrase in _phrases(small, piece, split=True):
                    if phrase not in garments[key]["with"]:
                        garments[key]["with"].append(phrase)
                garments[key]["tags"] += piece["tags"]
                break
    if "thigh_strap" in garments and "legwear" in garments and any(word in garments["legwear"]["words"] for word in ("thighhighs", "thighhigh", "pantyhose", "stockings")):
        piece = garments.pop("thigh_strap")
        garments["legwear"]["with"].append(_phrases("thigh_strap", piece)[0])
        garments["legwear"]["tags"] += piece["tags"]
    if "gloves" in garments and "sleeves" in garments and set(garments["gloves"]["words"]) <= {"bridal gauntlets"}:      # the sleeve's own cuff
        piece = garments.pop("gloves")
        garments["sleeves"]["with"].append("bridal gauntlet cuffs")
        garments["sleeves"]["tags"] += piece["tags"]
    if "bandage" in garments and "bandaged arm" in garments["bandage"]["words"]:
        garments["bandage"]["words"] = {"bandaged arm": 9}
    if "ribbon" in garments:
        if "hair_ornament" in garments:
            piece = garments.pop("ribbon")
            target = garments["hair_ornament"]
            target["tags"] += piece["tags"]
            for colour, weight in piece["colours"].items():
                target["colours"][colour] = target["colours"].get(colour, 0) + weight
            target["notes"].append("'ribbon'/'bow' 태그는 머리 리본으로 보았습니다. 옷에 달린 리본이 따로 있으면 파츠를 추가하거나 해당 옷의 words 에 적어 주세요.")
        else:
            garments["ribbon"]["check"] = True
            garments["ribbon"]["notes"].append("리본이 어디에 달린 것인지는 태그로 알 수 없습니다. words 를 고쳐 주세요 (예: 'red neck ribbon').")
    # Mismatched legwear: said by its own tags, or by "single ..." tags.
    if "legwear" in garments:
        legwear = garments["legwear"]
        singles = [tag for tag in legwear["tags"] if tag.startswith("single ")]
        if singles or any(tag in whole + agreed for tag in ("asymmetrical legwear", "uneven legwear", "mismatched legwear")):
            names = {"single thighhigh": "one thigh-high stocking", "single kneehigh": "one knee-high sock", "single sock": "one short sock"}
            pieces = [names[tag] for tag in singles if tag in names][:2]
            legwear["mismatched"] = pieces if len(pieces) == 2 else (pieces + ["one shorter sock"] if pieces else ["one long stocking", "one short sock"])
            for tag in ("asymmetrical legwear", "uneven legwear", "mismatched legwear"):
                if tag in whole + agreed + weak:
                    legwear["tags"].append(tag)
                    used.add(tag)
    for key, mine in garments.items():
        mine["faint"] = faint.get(key, {})
    out = []
    for key in _ORDER:
        if key not in garments:
            continue
        _, kind, layer, build, korean, slug, _ = _BY_KEY[key]
        mine = garments[key]
        words, name_ko = _phrases(key, mine)
        short = mine.get("short", words)
        colour = _colour(mine)
        use = True
        if build and not mine.get("whole"):
            # Only closer looks name it: often the tagger taking a detail for something else (a pouch for arm guards).
            use, mine["check"] = False, True
            mine["notes"].append("전체 그림에서는 태그가 나오지 않고 확대한 부분에서만 나온 파츠라 빼 두었습니다. 실제로 있으면 \"use\": true 로 바꾸세요.")
        if build and not colour and key not in ("frill", "garter", "suspenders"):
            mine["notes"].append("색을 말해 주는 태그가 없어 words 에 색이 없습니다. 색을 적어 주면 더 정확해집니다.")
        out.append({"id": f"{len(out) + 1:02d}", "kind": kind, "words": words, "short": short, "name_ko": name_ko, "slug": slug, "layer": layer,
                    "build": bool(build), "use": use, "check": bool(mine["check"]), "notes": mine["notes"],
                    "tags": list(dict.fromkeys(mine["tags"]))})
    clothes = sheet_gen.clothes_only(whole + agreed)
    unused = [tag for tag in clothes if tag not in used and not any(tag in part["tags"] for part in out)]
    return {"version": 1, "parts": out, "maybe": list(dict.fromkeys(maybe)), "unused_tags": unused}


def _colour(mine: dict) -> str:
    """The colour that outweighs every other colour the tags give a garment, or ''. When no tag that passed names a
    colour: the colour the tagger scores at least four times as high as any other for this garment (and not under
    0.02) - weak, but far better than none: a garment without a colour in the text takes its neighbour's."""
    ranked = sorted(mine["colours"].items(), key=lambda item: -item[1])
    if ranked and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]):
        return ranked[0][0]
    faint = sorted(mine.get("faint", {}).items(), key=lambda item: -item[1])
    if ranked:                                   # a tie among the tags: the faint scores may break it
        faint = [item for item in faint if item[0] in dict(ranked[:2]) and dict(ranked)[item[0]] == ranked[0][1]]
        return faint[0][0] if len(faint) > 1 and faint[0][1] >= 1.5 * faint[1][1] else ""
    if faint and faint[0][1] >= 0.02 and (len(faint) == 1 or faint[0][1] >= 4 * faint[1][1]):
        return faint[0][0]
    return ""


def _phrases(key: str, mine: dict, split: bool = False):
    """(English words, Korean name) of a garment; with split=True the "with" words it lends to a larger garment."""
    _, _, _, _, korean, _, table = _BY_KEY[key]
    order = {word: index for index, (word, _, _) in enumerate(table)}
    ranked = sorted(mine["words"].items(), key=lambda item: (-item[1], order[item[0]]))
    nouns = {word: noun for word, noun, _ in table}
    lends = {word: adjective for word, _, adjective in table}
    noun = nouns[ranked[0][0]]
    adjectives = list(mine["adjectives"])
    for word, _ in ranked[1:]:
        if lends[word] and lends[word] not in adjectives and lends[word] not in noun:
            adjectives.append(lends[word])
    if key == "footwear" and noun in ("shoes", "high heels"):       # a more telling word of a lesser weight
        for word, _ in ranked:
            if nouns[word] not in ("shoes", "high heels"):
                noun = nouns[word]
                break
    if key == "hair":
        styles = [lends[word] for word, _ in ranked if lends[word]]
        noun = nouns[ranked[0][0]] if not styles else "hair " + styles[0]
        adjectives = [a for a in adjectives if a in ("very long", "long", "short", "medium-length")][:1]
    if key in ("prop", "ears_tail", "hair_ornament", "headwear"):   # several different things under one heading
        strong = [word for word, weight in ranked if weight >= 2] or [ranked[0][0]]
        things = list(dict.fromkeys(nouns[word] for word in strong if nouns[word] not in ("weapon",)))
        if key == "prop" and "katana" in things:
            things = [thing for thing in things if thing != "sword"]
        if key == "ears_tail" and len([thing for thing in things if thing.endswith("ears")]) > 1:
            things = [thing for thing in things if thing != "animal ears"]
        mine["colours"] = {}                    # several things: a colour would be said of all of them
        noun = " and ".join(things[:4]) if things else noun
        adjectives = []
    adjectives = [a for a in adjectives if a not in noun and not (a == "thigh-high" and "knee-high" in noun)]
    if "kimono-style" in adjectives:            # says the same as "japanese-style", and reads best next to the noun
        adjectives = [a for a in adjectives if a not in ("japanese-style", "kimono-style")] + ["kimono-style"]
    if "red-and-white rope" in adjectives and "rope" in adjectives:
        adjectives.remove("rope")
    if "mini" in adjectives:
        adjectives = [a for a in adjectives if a != "mini"] + ["mini"]
    if "very long" in adjectives and "long" in adjectives:
        adjectives.remove("long")
    colour = _colour(mine)
    if split:
        return [" ".join(part for part in (colour, noun) if part)] + [w for w in mine["with"]]
    mine["short"] = "stockings and socks" if mine.get("mismatched") else noun      # what the other parts' instructions call it ("no boots")
    if mine.get("mismatched"):
        base = " ".join(part for part in (colour, *[a for a in adjectives if a not in ("thigh-high", "knee-high")]) if part)
        noun = f"mismatched {base + ' ' if base else ''}legwear ({' and '.join(mine['mismatched'])})"
        words = noun
        name_ko = "짝짝이 양말"
    else:
        words = " ".join(part for part in (colour, *adjectives, noun) if part) + mine.get("place_words", "")
        ko_noun = _NOUN_KO.get(noun, korean)
        ko_adjectives = [_ADJECTIVE_KO[a] for a in adjectives if a in _ADJECTIVE_KO and _ADJECTIVE_KO[a] not in ko_noun][:2]
        name_ko = " ".join(part for part in (COLOUR_KO.get(colour, ""), *ko_adjectives, ko_noun) if part)
        if key in ("prop", "ears_tail", "hair_ornament", "headwear") and " and " in noun:
            name_ko = korean
    if mine["with"]:
        withs = list(dict.fromkeys(mine["with"]))
        words += " with " + (", ".join(withs[:-1]) + " and " + withs[-1] if len(withs) > 1 else withs[0])
    return words, name_ko


PLAN_KEYS = ("id", "kind", "words", "words_tagger", "short", "name_ko", "side", "length", "colour", "build", "use", "check", "notes", "layer", "slug", "tags")
PLAN_HELP = ["그림을 그리기 전에 이 목록을 고칠 수 있습니다. words 는 그림 모델에게 주는 영어 설명입니다 (색 + 종류 + 특징, 예: blue cropped sailor-collar jacket with white cuffs).",
             "short 는 그 파츠를 한두 단어로 부르는 이름입니다 (예: jacket). 다른 파츠를 그릴 때 '이건 그리지 마'라고 말하는 데 씁니다.",
             "파츠를 빼려면 \"use\": false, 새 파츠는 항목을 복사해 id 를 바꾸면 됩니다. kind 는 " + " / ".join(parts.KINDS) + " 중 하나.",
             "side 는 한쪽에만 있는 파츠용입니다: both(기본, 양쪽) / left / right - 입은 사람 기준의 왼쪽·오른쪽입니다 (그림을 마주 보면 왼쪽 다리가 그림의 오른쪽). "
             "그림 모델은 좌우를 다르게 못 그리므로 양쪽에 그린 뒤 프로그램이 그쪽만 남깁니다. 좌우가 다른 양말은 파츠 두 개로 적으세요 (예: 니삭스 side left + 무릎 양말 side right).",
             "length 는 길이를 프로그램이 잘라 맞추는 값입니다 (그림 모델은 길이 말을 잘 안 듣습니다). null(기본) = 그린 대로. 팔 길이 wrist / forearm / elbow / upper arm 는 "
             "kind 가 gloves·top·dress·bodysuit 인 파츠에, 다리 길이 ankle / calf / knee / thigh 는 legwear·footwear 에, accessory·frill·other 에는 둘 다 쓸 수 있습니다 (그 밖의 kind 는 null). "
             "장갑·양말·신발은 손끝·발끝에서 그 높이까지 남기고, 윗옷·원피스의 소매와 words 에 sleeve·upper arm·shoulder·armband 가 있는 것(분리형 소매, 팔 붕대)은 어깨에서 그 높이까지 남깁니다. 자르기만 합니다(늘이지는 못함).",
             "side · length · colour 는 그린 그림을 그대로 두고 프로그램이 나중에 맞추는 값이라, 바꾸고 다시 실행하면 그림을 다시 그리지 않고 바로 반영됩니다. words 나 kind 를 바꾸면 그 파츠는 다시 그립니다.",
             "colour 는 색 보정입니다: keep(기본, 그린 색 그대로) / auto(원화에서 그 파츠의 색을 찾아 맞춤 - 확신이 없으면 그대로 두고 메모를 남깁니다) / \"#rrggbb\"(그 색으로). 무늬와 명암은 남기고 색조와 밝기만 옮깁니다.",
             "key 는 그림 모델에게 보여 줄 마네킹 색입니다 (auto / green / magenta / blue / grey). 의상에 없는 색이어야 옷만 깨끗이 잘립니다. auto 는 일러스트에 가장 적은 색을 고릅니다.",
             "title 은 분해도 맨 위에 쓰는 제목입니다 (비워 두면 그림 파일 이름).",
             "\"build\": false 인 것(머리, 머리 장식, 안경, 소품)은 목록에만 있고 아직 3D로 만들지 않습니다. \"check\": true 는 태그만으로는 확실하지 않은 파츠입니다.",
             "words_tagger 는 태거만으로 만든 원래 설명입니다(참고용, 그리는 데는 words 만 씁니다). 설명 모델(Qwen2.5-VL)이 그림을 보고 words 에 색·커프스·길이 등을 보탰고, "
             "무엇을 보탰는지는 notes 에 '설명 모델:' 로 적혀 있습니다. 틀렸으면 words 를 고치세요. 맨 위의 \"describe\": false 는 설명 모델을 쓰지 않았다는 뜻입니다."]


def write_plan(sheet_folder, data: dict, illustration=None) -> Path:
    """The list of parts as the file the user may correct before any picture is made. Every key of the plan and of
    its parts is written back, also keys this program does not know (an editor may keep its own beside ours)."""
    folder = Path(sheet_folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {"version": 1, "읽어 주세요": PLAN_HELP,
           "illustration": str(illustration) if illustration else data.get("illustration", ""),
           "title": data.get("title", ""),
           "key": data.get("key", "auto"),
           "parts": [{**{key: part[key] for key in PLAN_KEYS if key in part}, **{key: value for key, value in part.items() if key not in PLAN_KEYS}}
                     for part in data["parts"]],
           "maybe": data.get("maybe", []), "unused_tags": data.get("unused_tags", [])}
    out.update({key: value for key, value in data.items() if key not in out})
    path = folder / PLAN_FILE
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def read_plan(sheet_folder) -> dict:
    """parts_plan.json as the user left it, checked far enough that the drawing steps can rely on it."""
    path = Path(sheet_folder) / PLAN_FILE
    if not path.is_file():
        raise RuntimeError(f"{path} 가 없습니다. 먼저 파츠 목록을 만드세요 (parts_gen.make_plan).")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"{path} 를 읽을 수 없습니다 (JSON 오류: {error}). 고친 곳의 쉼표와 따옴표를 확인하세요.") from None
    if not isinstance(data.get("parts"), list) or not data["parts"]:
        raise RuntimeError(f"{path} 에 \"parts\" 목록이 없거나 비어 있습니다.")
    taken = set()
    for index, part in enumerate(data["parts"], 1):
        if not str(part.get("words", "")).strip():
            raise RuntimeError(f"{path}: {index}번째 파츠에 \"words\" (영어 설명) 가 없습니다.")
        part.setdefault("kind", parts.classify_name(part["words"])["kind"])
        if part["kind"] not in parts.KINDS:
            raise RuntimeError(f"{path}: {index}번째 파츠의 kind \"{part['kind']}\" 는 쓸 수 없습니다. {' / '.join(parts.KINDS)} 중 하나로 고쳐 주세요.")
        part["id"] = str(part.get("id") or f"{index:02d}")
        if part["id"] in taken:
            raise RuntimeError(f"{path}: id \"{part['id']}\" 가 두 번 나옵니다. 파츠마다 다른 id 를 주세요.")
        taken.add(part["id"])
        part.setdefault("name_ko", part["words"])
        part.setdefault("short", part["words"])
        part.setdefault("build", part["kind"] not in ("hair", "headwear", "eyewear", "prop"))
        part.setdefault("use", True)
        part.setdefault("slug", parts.classify_name(part["words"])["slug"])
        part.setdefault("layer", LAYER_RULES.get(part["kind"], LAYER_RULES["other"])[0])
        part.setdefault("notes", [])
        try:
            part.update(part_keys(part))
        except ValueError as error:
            raise RuntimeError(f"{path}: {index}번째 파츠({part['id']}) - {error}") from None
    data.setdefault("key", "auto")
    if data["key"] not in ("auto", "grey") + tuple(klein.KEYS):
        raise RuntimeError(f"{path} 의 key 는 auto, grey, {', '.join(klein.KEYS)} 중 하나여야 합니다 (지금: {data['key']}).")
    return data


def make_plan(illustration, sheet_folder, settings: dict, log=print, describe_it: bool | None = None) -> Path:
    """Illustration -> parts_plan.json: the tagger's list, then (when the describer model is there) what a
    vision-language model sees that the tagger cannot say - see `describe`. An existing plan is not overwritten:
    the user may have corrected it; delete the file to have it made again.

    The describer runs for a NEW plan unless `describe_it` is False or settings sheet_generator "describe" is false,
    and for an existing plan only when its top-level "describe" is true and it carries no "described" record yet.
    The tagger's plan alone is kept beside it as parts_plan.tagger.json; when the model is missing or fails, it is
    the plan."""
    folder = Path(sheet_folder)
    path = folder / PLAN_FILE
    if path.is_file():
        log(f"{path} 가 이미 있어 그대로 씁니다 (다시 만들려면 파일을 지우세요).")
        try:
            asked = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return path
        if asked.get("describe") is True and "described" not in asked:
            _described(illustration, folder, read_plan(folder), settings, log)
        return path
    found = read_tags(illustration, settings, log=log)
    data = plan(found)
    wanted = describe_it if describe_it is not None else (settings or {}).get("sheet_generator", {}).get("describe", True) is not False
    data["describe"] = bool(wanted)
    path = write_plan(folder, data, illustration)
    (folder / "parts_tags.json").write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    if wanted:
        _described(illustration, folder, read_plan(folder), settings, log, tags=found.get("whole", []))
    log(f"파츠 목록: {path}")
    return path


# ---------------------------------------------------------------------------------------------------------
# 1b. The describer: what the tagger cannot see, asked of a vision-language model (qwen.py)
#
# The tagger gives "jacket, sailor collar, gloves, thighhighs". It cannot say that the collar is white, that the
# sleeves end in white cuffs, that the gloves stop at the wrist or that there is a second ribbon at the neck -
# and what the words do not say klein does not draw. Qwen2.5-VL 7B can be asked. What it is asked, and how, is
# the result of work\parts_v3 (NOTES.md sections 3-6), in short:
#   * It answers to the FORM of a question. Offered slots or a list ("colour, length, material, trims") it fills
#     every one, also for things that are not there; asked yes or no it says yes (15 of 15). So nothing is asked
#     openly but one colour word, and one plain sentence for the shoes (the only close-up that shows one garment).
#   * A choice by letter with a "nothing" among the choices is the one form that gets a "no". Every such
#     question is asked in several orders of the choices and counts only when all answers agree (_choice).
#   * It is asked only about what the tagger already named (the colour of a sailor collar that has none, the
#     cuffs of long sleeves, the length of gloves): asked about cuffs of a sleeveless shirt it names a colour.
#   * Left and right: only for small one-off pieces (a rope on one thigh, a bandage on one arm), on the close-up,
#     three orders, all agreeing. Two different socks are NOT found (never one agreed answer) - that stays a
#     correction by hand ("side" in the plan).

DESCRIBE_FILE = "parts_describe.json"       # every question and answer of the last describe(), for whoever doubts a word
_LOOKS = {"whole": (0.0, 1.0), "upper": (0.08, 0.55), "neck": (0.10, 0.38), "middle": (0.30, 0.75), "legs": (0.45, 1.0), "feet": (0.72, 1.0)}
_KIND_LOOK = {"neckwear": "neck", "top": "upper", "dress": "middle", "bodysuit": "middle", "gloves": "upper", "skirt": "middle", "bottom": "middle",
              "frill": "middle", "legwear": "legs", "footwear": "feet"}
_COLOUR_KNOWN = set(COLOURS) | {"teal", "turquoise", "cyan", "magenta", "violet", "lavender", "cream", "ivory", "tan", "maroon", "crimson", "scarlet",
                               "khaki", "olive", "charcoal", "indigo", "peach"}
_COLOUR_SHADES = ("dark", "light", "pale", "deep", "bright")
_ORDERS3 = ((0, 1, 2), (2, 1, 0), (1, 0, 2))
_ORDERS4 = ((0, 1, 2, 3), (3, 2, 1, 0), (2, 0, 3, 1))
_ORDERS5 = ((0, 1, 2, 3, 4), (4, 3, 2, 1, 0), (2, 0, 3, 1, 4))
AUTO_KINDS = ("legwear", "gloves", "footwear")      # a colour the describer and the tagger disagree on is looked up in the illustration for these
SIDE_KINDS_ASKED = ("accessory", "frill", "other", "gloves")    # pieces that may sit on one arm or thigh only; socks and shoes are pairs
LAST_DESCRIBE: list[dict] = []


def close_ups(illustration) -> dict[str, Image.Image]:
    """The illustration's figure on white, whole and in bands of its box (_LOOKS), as the describer is shown them."""
    from . import qwen

    picture = Image.open(illustration)
    mask = klein.figure_mask(picture)
    pixels = np.asarray(klein.flat(picture)).copy()
    pixels[~mask] = 255
    flat = Image.fromarray(pixels)
    rows, columns = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
    top, bottom, left, right = int(rows[0]), int(rows[-1]), int(columns[0]), int(columns[-1])
    out = {}
    for name, (y0, y1) in _LOOKS.items():
        box = (max(left - 8, 0), max(int(top + (bottom - top) * y0) - 8, 0), min(right + 8, flat.width), min(int(top + (bottom - top) * y1) + 8, flat.height))
        crop = flat.crop(box)
        if name != "whole":      # without the empty sides of a close-up
            inside = np.nonzero(mask[box[1]:box[3], box[0]:box[2]].any(axis=0))[0]
            if len(inside):
                crop = crop.crop((max(int(inside[0]) - 8, 0), 0, min(int(inside[-1]) + 8, crop.width), crop.height))
        out[name] = qwen.fit(crop)
    return out


def _colour_answer(text: str) -> str | None:
    """"Dark blue." -> "dark blue", "Red and white" -> "red-and-white"; None for anything that is not one or two colours."""
    words = re.findall(r"[a-z]+", str(text).lower().replace("gray", "grey"))
    if not words or len(words) > 4 or any(word not in _COLOUR_KNOWN and word not in _COLOUR_SHADES and word != "and" for word in words):
        return None
    if not any(word in _COLOUR_KNOWN for word in words) or words[-1] in _COLOUR_SHADES + ("and",):
        return None
    return "-".join(words) if "and" in words else " ".join(words)


def _colours_in(words: str) -> list[str]:
    return [word for word in re.findall(r"[a-z]+", str(words).lower().replace("gray", "grey")) if word in _COLOUR_KNOWN]


def describe(illustration, data: dict, settings: dict, log=print, tags=()) -> dict:
    """The plan with what the describer model sees added (returns `data`, changed in place; unchanged when the
    model is not there). Per built part: "words" rewritten (the tagger's kept as "words_tagger"), "length", "side"
    and "colour" set where the answer was clear, a note "설명 모델: ..." for everything it did; a ribbon at the neck
    the tagger folded into the hair ribbons is ADDED as a part with "check": true. `tags`: the tagger's tags of
    the whole picture (a figure seen from behind gets no "side": picture-left is then not her right).
    Every question and answer of the run is left in LAST_DESCRIBE (make_plan writes it to parts_describe.json).

    Rules: see the comment above. What it cannot do: two different socks, a bandage on an arm of which the other is
    hidden, two-coloured scarves, anything the tagger has no word for besides the neck ribbon."""
    from . import qwen

    options = (settings or {}).get("sheet_generator", {})
    LAST_DESCRIBE.clear()
    if not qwen.available(options):
        return data
    started = time.time()
    pictures = close_ups(illustration)
    built = built_parts(data)
    from_behind = any(tag in ("from behind", "back", "facing away") for tag in tags)
    changed = []

    with qwen.Describer(options, log=log) as model:
        def ask(look: str, question: str, limit: int = 8, first: str | None = None, label: str = "") -> str:
            if first:
                answer = first + " " + model.ask(pictures[look], qwen.chat(question) + first, max_tokens=limit, raw=True)
            else:
                answer = model.ask(pictures[look], question, max_tokens=limit)
            LAST_DESCRIBE.append({"about": label, "look": look, "question": question, "answer": answer})
            return answer

        def choice(look: str, lead: str, choices: list[tuple[str, str]], orders, label: str) -> str | None:
            """The key of the choice the model picks in EVERY order of the choices, else None."""
            picked = []
            for order in orders:
                text = lead + " Write one letter.\n" + "\n".join(f"{letter}: {choices[index][1]}" for letter, index in zip("ABCDE", order))
                answer = ask(look, text, 4, label=label).strip()[:1].upper()
                picked.append(choices[order["ABCDE".index(answer)]][0] if answer and answer in "ABCDE"[:len(order)] else None)
                if picked[-1] is None or picked[-1] != picked[0]:
                    return None
            return picked[0]

        def note(part: dict, text: str) -> None:
            part.setdefault("notes", []).append("설명 모델: " + text)
            if part["id"] not in changed:
                changed.append(part["id"])

        for part in built:
            kind, short = part["kind"], part.get("short") or part["words"]
            words = part["words"]
            part.setdefault("words_tagger", words)
            limb = _limb_of(part)
            look = "feet" if kind == "footwear" else "legs" if limb == "leg" else "upper" if limb == "arm" else _KIND_LOOK.get(kind, "whole")
            mine = _colours_in(words)
            # the main colour: put in when the tagger had none; looked up in the illustration when the two disagree
            seen_colour = _colour_answer(ask(look, f"What colour is the {short} of this character? Answer with one or two colour words only.", 8, label=f"{part['id']} colour"))
            if seen_colour and not mine:
                # an open answer cannot be asked in several orders: it counts when the whole picture gives the same colour as the close-up
                again = seen_colour if look == "whole" else _colour_answer(
                    ask("whole", f"What colour is the {short} of this character? Answer with one or two colour words only.", 8, label=f"{part['id']} colour, whole picture"))
                if again == seen_colour:
                    words = f"{seen_colour} {words}"
                    note(part, f"색을 말하는 태그가 없어 그림에서 본 색({seen_colour})을 넣었습니다.")
            elif (seen_colour and kind in AUTO_KINDS and mine[0] not in _colours_in(seen_colour) and (part.get("colour") or "keep") == "keep"
                  and not re.search(r"sheer|see-through|fishnet|mesh|lace", words)):       # through thin cloth it names the skin or what lies behind
                part["colour"] = "auto"
                note(part, f"태거는 {mine[0]}, 설명 모델은 {seen_colour} 라고 해서 색을 원화에서 찾아 맞춥니다 (colour: auto).")
            # a sailor collar without a colour
            found = re.search(r"(\w+ )?sailor collar", words)
            if kind in SLEEVE_KINDS and found and (found.group(1) or "").strip() not in _COLOUR_KNOWN:
                collar = _colour_answer(ask("upper", f"What colour is the sailor collar of the {short}? Answer with one or two colour words only.", 8, label=f"{part['id']} collar"))
                if collar:
                    words = words.replace("sailor collar", f"{collar} sailor collar", 1)
                    note(part, f"세일러 칼라의 색({collar})을 넣었습니다.")
            # cuffs of long sleeves
            if kind in SLEEVE_KINDS and re.search(r"long[- ]sleeve", words) and "cuff" not in words:
                ends = choice("upper", f"What are the ends of the sleeves of the {short} like?",
                              [("none", "there are no sleeves"), ("plain", "plain, the same colour as the sleeve"), ("cuffs", "cuffs of another colour"), ("frills", "frills")],
                              _ORDERS4, f"{part['id']} sleeve ends")
                if ends == "cuffs":
                    cuffs = _colour_answer(ask("upper", f"What colour are the cuffs at the end of the sleeves of the {short}? Answer with one or two colour words only.", 8,
                                               label=f"{part['id']} cuffs"))
                    if cuffs and cuffs not in mine[:1]:
                        words += (" and " if " with " in words else " with ") + f"{cuffs} cuffs"
                        note(part, f"소매 끝의 커프스({cuffs})를 넣었습니다.")
            # how far gloves reach
            if kind == "gloves" and "glove" in words.lower():
                reach = choice("upper", "How far up the arm do the gloves reach?",
                               [("none", "there are no gloves"), ("wrist", "they end at the wrist"), ("forearm", "they cover half of the forearm"),
                                ("elbow", "they reach the elbow"), ("upper arm", "they reach above the elbow")], _ORDERS5, f"{part['id']} glove length")
                if reach in ARM_LENGTHS:
                    part["length"] = reach
                    adjective = {"wrist": "short wrist-length", "forearm": "forearm-length", "elbow": "elbow-length", "upper arm": "long above-the-elbow"}[reach]
                    words = re.sub(r"\b(?:half |elbow |long |short )*gloves\b", f"{adjective} gloves", words, count=1)
                    if "하프 " in str(part.get("name_ko", "")):      # the tagger's "half gloves", now known to be something else
                        part["name_ko"] = part["name_ko"].replace("하프 ", "짧은 " if reach == "wrist" else "")
                    note(part, f"장갑 길이: {reach} (length 로 잘라 맞춥니다).")
                elif reach == "none":
                    part["check"] = True
                    note(part, "그림에서 장갑을 찾지 못했습니다. 장갑이 없으면 \"use\": false 로 바꾸세요.")
            # socks and stockings: how high, and whether the skin shows through
            if kind == "legwear" and "mismatched" not in words:
                high = choice("legs", f"How high do the {short} reach at their longest?",
                              [("ankle", "to the ankle"), ("calf", "to the middle of the calf"), ("knee", "to just under the knee"), ("thigh", "over the knee, onto the thigh")],
                              _ORDERS4, f"{part['id']} legwear length")
                if high in ("ankle", "calf", "knee"):
                    part["length"] = high
                    word = {"ankle": "ankle", "calf": "calf-high", "knee": "knee-high"}[high]
                    lengths = r"\b(?:thigh-high|knee-high|calf-high|ankle)\b"
                    words = re.sub(lengths, word, words, count=1) if re.search(lengths, words) else f"{word} {words}"
                    note(part, f"양말 길이: {high} (length 로 잘라 맞춥니다).")
                elif high == "thigh" and "knee-high" in words:
                    words = words.replace("knee-high", "thigh-high", 1)
                    note(part, "양말이 무릎 위까지 올라옵니다 (knee-high -> thigh-high).")
                if not re.search(r"sheer|see-through|fishnet|mesh", words):
                    cloth = choice("legs", f"What are the {short} like?",
                                   [("opaque", "opaque cloth"), ("sheer", "thin see-through cloth, the skin shows through"), ("fishnet", "fishnet")], _ORDERS3,
                                   f"{part['id']} sheer")
                    if cloth in ("sheer", "fishnet"):
                        words = f"{cloth} {words}"
                        note(part, f"비치는 천입니다 ({cloth}).")
            # shoes: the one close-up that shows a single garment - one plain sentence, its "with ..." taken over
            if kind == "footwear" and " with " not in words:
                sentence = ask("feet", f"Describe the {short} of this character in one short sentence. Only what is clearly visible in the picture.", 40,
                               first=f"The {short}", label=f"{part['id']} sentence")
                found = re.search(r"\bwith (.+?)(?:\.|;|$)", sentence)
                if found:
                    clause = re.split(r",? and (?:appear|seem|look|they|it|the)\b|,? which\b|,? that\b|,? reaching\b|,? giving\b", found.group(1))[0].strip(" ,")
                    if 1 <= len(clause.split()) <= 12 and not re.search(r"sock|stocking|leg|skirt|appear|seem", clause):
                        words += " with " + clause
                        note(part, f"신발의 장식을 넣었습니다 ({clause}).")
            # a small piece on one arm or thigh only
            if limb and kind in SIDE_KINDS_ASKED and (part.get("side") or "both") == "both" and not from_behind:
                where = "thigh" if "thigh" in words else limb
                side = choice("legs" if limb == "leg" else "upper", f"Look at the {short}. Where is it worn?",
                              [("both", f"on both {where}s"), ("left", f"only on the {where} at the left side of the picture"),
                               ("right", f"only on the {where} at the right side of the picture")], _ORDERS3, f"{part['id']} side")
                if side in ("left", "right"):
                    part["side"] = "right" if side == "left" else "left"       # the wearer's side: she faces us
                    note(part, f"한쪽에만 있습니다: 그림의 {'왼쪽' if side == 'left' else '오른쪽'} = 입은 사람의 {'오른쪽' if side == 'left' else '왼쪽'} (side: {part['side']}).")
            if words != part["words"]:
                part["words"] = words
                if part["id"] not in changed:
                    changed.append(part["id"])

        # at the neck: a choker the tagger calls "collar", a ribbon bow it folded into the hair ribbons
        neck = [part for part in built if part["kind"] == "neckwear"]
        things = [("scarf", "scarf"), ("neckerchief", "neckerchief"), ("choker", "choker band"), ("ribbon", "ribbon bow"), ("necktie", "necktie"), ("none", "none of these")]
        there = None
        for order in ((0, 1, 2, 3, 4, 5), (3, 4, 0, 2, 1, 5)):
            text = ("Which of these does the character wear at the neck? Write the letters of all that are clearly there, then stop.\n"
                    + "\n".join(f"{letter}: {things[index][1]}" for letter, index in zip("ABCDEF", order)))
            letters = set(re.findall(r"(?<![A-Za-z])([A-F])(?![A-Za-z'])", ask("neck", text, 24, label="neck")))
            named = {things[order["ABCDEF".index(letter)]][0] for letter in letters}
            there = named if there is None else there & named
        there = there or set()
        for part in neck:
            if "choker" in there and re.search(r"\bcollar$", part["words"]):
                band = choice("neck", "What is on the choker band around the neck?",
                              [("none", "there is no choker band"), ("plain", "nothing, a plain band"), ("buckle", "a buckle"), ("pendant", "a bell or a pendant")],
                              _ORDERS4, f"{part['id']} choker")
                if band in ("plain", "buckle", "pendant"):
                    colour = (_colours_in(part["words"]) or ["black"])[0]
                    part["words"] = f"{colour} choker" + {"plain": "", "buckle": " with a buckle", "pendant": " with a small pendant"}[band]
                    part["short"], part["name_ko"] = "choker", f"{COLOUR_KO.get(colour, '')} 초커".strip()
                    note(part, "목의 밴드는 초커입니다" + (" (버클 있음)." if band == "buckle" else "."))
        if "ribbon" in there and not any(re.search(r"scarf|neckerchief|necktie|bow tie|ribbon|bow\b", part["words"]) for part in neck):
            colour = _colour_answer(ask("neck", "What colour is the ribbon bow at the neck? Answer with one or two colour words only.", 8, label="neck ribbon colour"))
            taken = [int(part["id"]) for part in data["parts"] if str(part.get("id", "")).isdigit()]
            added = {"id": f"{max(taken, default=0) + 1:02d}", "kind": "neckwear", "words": f"{colour + ' ' if colour else ''}ribbon bow at the neck", "short": "neck ribbon",
                     "name_ko": f"{COLOUR_KO.get(colour or '', '')} 목 리본".strip(), "slug": "neck_ribbon", "layer": 6, "build": True, "use": True, "check": True,
                     "notes": ["설명 모델: 목에 리본이 보여 파츠를 추가했습니다 (태거는 머리 리본과 구별하지 못합니다). 없으면 \"use\": false 로 바꾸세요."], "tags": []}
            data["parts"].append(added)
            changed.append(added["id"])
        loaded = model.loaded_in
    data["described"] = {"model": options.get("describer_model", qwen.MODEL), "seconds": round(time.time() - started, 1), "load_seconds": loaded,
                         "questions": len(LAST_DESCRIBE), "changed": changed}
    log(f"설명 모델이 질문 {len(LAST_DESCRIBE)}개에 답했습니다 ({time.time() - started:.0f}초). 바뀐 파츠: {', '.join(changed) or '없음'}")
    return data


def _described(illustration, folder: Path, data: dict, settings: dict, log, tags=()) -> None:
    """describe() run on a plan that is already on disk, safely: whatever goes wrong, the plan on disk stays."""
    import shutil

    from . import qwen

    if not qwen.available((settings or {}).get("sheet_generator", {})):
        log("설명 모델(ComfyUI\\models\\text_encoders\\" + qwen.MODEL + ")이 없어 태거만으로 파츠 목록을 만듭니다.")
        return
    shutil.copy(folder / PLAN_FILE, folder / "parts_plan.tagger.json")
    try:
        data = describe(illustration, data, settings, log=log, tags=tags)
        for part in data["parts"]:
            part.update(part_keys(part))         # a value the plan cannot hold must not reach the file
    except Exception as error:      # noqa: BLE001 - the describer is an extra: the tagger's plan is the fallback
        log(f"설명 모델이 실패해 태거만으로 만든 파츠 목록을 씁니다: {error}")
        return
    if "described" in data:
        write_plan(folder, data)
        (folder / DESCRIBE_FILE).write_text(json.dumps(LAST_DESCRIBE, ensure_ascii=False, indent=1), encoding="utf-8")


def plan_picture(sheet_folder, illustration=None, log=print) -> Path:
    """plan_check.jpg: the list of parts as a checklist beside the illustration - what to hold against the picture
    before anything is drawn (see from_illustration, `plan_only`)."""
    folder = Path(sheet_folder)
    data = read_plan(folder)
    source = illustration or data.get("illustration")
    rows = data["parts"]
    big, normal, small = _font(26, True), _font(19), _font(15)
    height = max(140 + 74 * len(rows), 900)
    sheet = Image.new("RGB", (1700, height), (250, 250, 251))
    draw = ImageDraw.Draw(sheet)
    if source and Path(str(source)).is_file():
        picture = klein.flat(Image.open(source), (30, 32, 40))
        picture.thumbnail((560, height - 40))
        sheet.paste(picture, (20 + (560 - picture.width) // 2, 20))
    x = 610
    draw.text((x, 18), f"{data.get('title') or folder.name} - 파츠 목록 확인 ({PLAN_FILE})", fill=(20, 24, 32), font=big)
    draw.text((x, 58), "그림과 다르면 words(영어 설명)를 고치세요: 색, 길이, 소매·칼라·커프스, 한쪽에만 있는 것. 빠진 파츠는 항목을 추가하세요.", fill=(71, 85, 105), font=small)
    draw.text((x, 80), f"마네킹 색(key): {data.get('key', 'auto')}    초록 = 3D로 만듦, 회색 = 목록에만, 빨강 = 확인 필요(check)", fill=(71, 85, 105), font=small)
    y = 118
    for part in rows:
        built = part.get("use", True) and part.get("build", True)
        colour = (200, 30, 45) if part.get("check") else (15, 118, 110) if built else (120, 128, 140)
        draw.text((x, y), f"{part['id']}  {part.get('name_ko', '')}   [{part['kind']}]" + ("" if built else "   - 3D 미포함"), fill=colour, font=normal)
        for index, line in enumerate(_wrap_words(part["words"], small, 1050, draw)[:2]):
            draw.text((x + 44, y + 26 + index * 19), line, fill=(30, 41, 59), font=small)
        y += 74
    if data.get("maybe"):
        draw.text((x, min(y, height - 30)), "태거가 확신하지 못해 뺀 것: " + ", ".join(data["maybe"])[:150], fill=(120, 128, 140), font=small)
    path = folder / "plan_check.jpg"
    sheet.save(path, "JPEG", quality=90)
    log(f"파츠 목록 확인용 그림: {path}")
    return path


def built_parts(data: dict) -> list[dict]:
    return [part for part in data["parts"] if part.get("use", True) and part.get("build", True)]


def outfit_words(data: dict) -> str:
    """The outfit as one list for the turnaround instruction."""
    return ", ".join(drawn_words(part, turnaround=True) for part in built_parts(data))


# ---------------------------------------------------------------------------------------------------------
# 2. Drawing on the template, measured

HEIGHT = 1024               # klein draws the three-view picture 1808x1024 (16 s on a 3080 Ti)
# A picture passes when in every view the bare parts of the mannequin lie within SHIFT_LIMIT pixels of the
# template (at 1024 pixels a 1.6 m body is about 930 pixels tall: 1 pixel is 1.7 mm, the limit about 7 mm,
# which is what a cloth layer stands off the skin anyway) and the mannequin's grey has changed by less than
# GREY_LIMIT (above that klein has redrawn the body darker and it cannot be told from cloth when cutting).
SHIFT_LIMIT = 4
GREY_LIMIT = 14.0
TRIES = 4
# SIDE_NOTE. The SIDE view of a three-view picture does not decide whether the picture is drawn again: klein moves the
# side mannequin 6-8 px in nearly every part picture (front and back 0-4), and a part with cloth hanging beside the
# body (a long scarf) measures 17-23 px there whatever the seed, because light cloth passes for mannequin. A whole
# re-roll for that threw away pictures whose front and back were right. Every side view over the limit is drawn
# again alone afterwards (tidy; 7 of 7 came out at 0-1 px on sample_c), or left out of the 3D step.
P90_COVERAGE = 0.4          # the outline's 90th percentile is trusted only when this share of the body's outline is bare: on a fully
                            # dressed figure light cloth passes for mannequin and a cape beside the body read as "33 px off"
CUT_SLACK = SHIFT_LIMIT + 1     # a mannequin that passed may sit this far off: its outline must not end up in the cut layer


def prepare(sheet_folder, profile=None, template_from=None, log=print) -> Path:
    """A sheet folder with the body template in it (template\\body_<view>.png). From the avatar profile (pure
    Python, a few seconds), or copied from another sheet folder of the same avatar."""
    import shutil

    from . import sheet

    folder = Path(sheet_folder)
    if (folder / "template" / "body_front.png").is_file():
        return folder
    if template_from is not None:
        source = Path(template_from) / "template"
        if not (source / "body_front.png").is_file():
            raise RuntimeError(f"{source} 에 몸 템플릿(body_front.png)이 없습니다. 템플릿이 있는 시트 폴더를 주세요.")
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, folder / "template")
        return folder
    if profile is None:
        raise RuntimeError(f"{folder} 에 몸 템플릿이 없습니다. 아바타 프로필을 주거나 (profile), 템플릿이 있는 시트 폴더를 주세요 (template_from).")
    sheet.templates(profile, folder, 2048, arms_down=sheet.ARMS_DOWN, log=log)
    return folder


def template3(sheet_folder, height: int = HEIGHT) -> tuple[Image.Image, dict]:
    """The three mannequins side by side as klein is shown them, and where each view is: {view: (x0, x1)}."""
    cells, x = {}, 0
    for view in VIEWS:
        width = klein.body_template(sheet_folder, view, height).width
        cells[view] = (x, x + width)
        x += width
    picture = klein.three_views(sheet_folder, height, VIEWS)
    rows = np.nonzero((np.asarray(picture.convert("L")) < 246).any(axis=1))[0]
    _FIGURE_ROWS[picture.height] = (int(rows[0]), int(rows[-1]))
    return picture, cells


def check(template: Image.Image, drawn: Image.Image, cells: dict, grey_limit: float | None = GREY_LIMIT) -> dict:
    """How well a three-view picture kept the mannequins of the template: per view {"shift": pixels the bare parts
    have moved (the larger of the worst part and the outline's median), "grey": how much the bare body's grey
    changed (`grey_limit` None: not judged - a picture that is not cut may darken), "coverage": the share of the body outline that was bare and could be compared}, and "ok", "score"
    (smaller is better) for the whole picture. A view whose body is all covered cannot be measured: shift None."""
    out = {"views": {}}
    worst, greys = 0.0, []
    for view, (x0, x1) in cells.items():
        base, cell = template.crop((x0, 0, x1, template.height)), drawn.crop((x0, 0, x1, drawn.height))
        shift = klein.measure_shift(base, cell)
        median, coverage = shift["outline"]["median"], shift["outline"]["coverage"]
        # Of the parts' fits only those that fit: white shoes count as bare mannequin and fit nowhere (error above 2),
        # and a straight lower leg looks the same shifted along itself, so only its sideways shift is known.
        # (Trunk and thighs likewise: long outlines that run down the picture.)
        fits = [abs(value["dx"]) if name in ("lower_legs", "thighs", "trunk") else max(abs(value["dx"]), abs(value["dy"]))
                for name, value in shift["parts"].items() if value["error"] <= 2.0]
        p90 = shift["outline"].get("p90")
        if coverage < 0.03 and not fits:
            moved = None
        else:
            # Half the 90th percentile as well: a tenth of the bare outline more than twice the limit away is a
            # limb that moved, whatever the median says (the stage-2 judge found a leg 7 px off reported as 2).
            moved = max(float(max(fits, default=0)), float(median or 0.0) if coverage >= 0.05 else 0.0,
                        float(p90 or 0.0) / 2.0 if coverage >= P90_COVERAGE else 0.0)
        grey = klein.mannequin_kept(base, cell)
        out["views"][view] = {"shift": moved, "grey": round(grey, 1), "coverage": coverage, "bare": shift["bare"], "p90": p90,
                              "parts": {name: [value["dx"], value["dy"]] for name, value in shift["parts"].items()}}
        worst = max(worst, moved or 0.0)
        greys.append(grey if grey < 255 else 0.0)
    out["shift"] = worst
    out["grey"] = round(max(greys), 1)
    # A picture of all three views: front and back within the limit; the side is only flagged ("off") and drawn
    # again alone by tidy (see SIDE_NOTE). A picture of one view alone: within the limit.
    lenient = len(cells) > 1
    in_place = all((value["shift"] or 0.0) <= SHIFT_LIMIT for view, value in out["views"].items() if not (lenient and view == "left"))
    out["off"] = [view for view, value in out["views"].items() if (value["shift"] or 0.0) > SHIFT_LIMIT]
    out["ok"] = in_place and (grey_limit is None or out["grey"] <= grey_limit)
    out["score"] = round(worst + (0.0 if grey_limit is None else max(out["grey"] - 6.0, 0.0) * 0.5), 2)
    return out


def shift_text(result: dict) -> str:
    """"정면 0 · 측면 2 · 후면 1 px" for a check()."""
    names = {"front": "정면", "left": "측면", "back": "후면"}
    return " · ".join(f"{names[view]} {'?' if value['shift'] is None else format(value['shift'], '.0f')}" for view, value in result["views"].items()) + " px"


def shown(template: Image.Image, key: str | None) -> Image.Image:
    """The template as klein is shown it: grey on white, or in the key colour."""
    return klein.keyed(template, key) if key else template


def seen(template: Image.Image, drawn: Image.Image, key: str | None) -> Image.Image:
    """What klein drew, with the mannequin grey on white again (a keyed picture is un-keyed)."""
    return klein.unkeyed(drawn, key, template) if key else drawn


def tone(key: str | None) -> dict:
    """The words of an instruction that depend on the mannequin's colour."""
    if not key:
        return {"body": "grey", "light": "light grey", "ground": "White background."}
    return {"body": key, "light": key, "ground": f"The same flat pale {key} background as in image 1, no shadows."}


def draw_checked(instruction: str, references: list, template: Image.Image, cells: dict, *, key: str | None = None, seed: int = 1, tries: int = TRIES,
                 options: dict | None = None, judge=None, grey_limit: float | None = GREY_LIMIT, log=print, what: str = "") -> tuple[Image.Image, dict]:
    """klein draws `instruction` over the template until the mannequins stay in place (check) or the tries are
    used up; the best picture AS DRAWN (keyed if `key`) and its record {"seed", "tries", "check", "seconds", "instruction"}.

    `template` is the grey one (what is measured against); references[0] is what klein is shown (shown(template, key)).
    `judge(picture, check) -> (ok, score)` may add its own conditions (is the part there at all?).
    With a key colour the grey is not judged: the cut goes by colour, a darker mannequin does no harm."""
    best = None
    started = time.time()
    if key:
        grey_limit = None
    for attempt in range(tries):
        picture = klein.edit(instruction, references, template.size, seed + attempt, options=options)
        result = check(template, seen(template, picture, key), cells, grey_limit)
        ok, score = result["ok"], result["score"]
        if judge is not None:
            ok, score = judge(picture, result)
            result["ok"], result["score"] = ok, score
        log(f"  {what} seed {seed + attempt}: {shift_text(result)}, 회색 변화 {result['grey']:.0f}{' - 통과' if ok else ''}")
        if best is None or (ok, -score) > (best[1]["check"]["ok"], -best[1]["check"]["score"]):
            best = (picture, {"seed": seed + attempt, "check": result})
        if ok:
            break
    picture, record = best
    record.update(tries=attempt + 1, seconds=round(time.time() - started, 1), instruction=instruction)
    return picture, record


# ---------------------------------------------------------------------------------------------------------
# 3. Cutting, keeping, showing

def _font(size: int, bold: bool = False):
    for name in (("malgunbd.ttf", "malgun.ttf") if bold else ("malgun.ttf",)) + ("arial.ttf",):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def cut_views(template: Image.Image, drawn: Image.Image, cells: dict, key: str | None = None) -> dict[str, Image.Image]:
    """{view: RGBA of what a three-view picture shows besides the mannequin}, each as large as its view of the
    template and registered to it. `drawn` as klein drew it: by colour when keyed (klein.cut_keyed), else by
    difference from the grey template (klein.cut_layer)."""
    if key:
        return {view: klein.cut_keyed(drawn.crop((x0, 0, x1, drawn.height)), key, template.crop((x0, 0, x1, template.height)))
                for view, (x0, x1) in cells.items()}
    return {view: klein.cut_layer(template.crop((x0, 0, x1, template.height)), drawn.crop((x0, 0, x1, drawn.height)), slack=CUT_SLACK)
            for view, (x0, x1) in cells.items()}


def _trim(layer: Image.Image, margin: int = 8) -> tuple[Image.Image, list[int]] | None:
    """A layer cut down to what it shows, with a small margin; None when it shows nothing."""
    box = layer.getchannel("A").point(lambda value: 255 if value > 16 else 0).getbbox()
    if box is None:
        return None
    box = [max(box[0] - margin, 0), max(box[1] - margin, 0), min(box[2] + margin, layer.width), min(box[3] + margin, layer.height)]
    return layer.crop(box), box


def on_dark(layers: dict[str, Image.Image], background=(38, 42, 52)) -> Image.Image:
    """Cut layers side by side on a dark background: holes and leftovers of the mannequin show at once."""
    width = sum(layer.width for layer in layers.values())
    height = max(layer.height for layer in layers.values())
    sheet = Image.new("RGBA", (width, height), tuple(background) + (255,))
    x = 0
    for layer in layers.values():
        sheet.alpha_composite(layer, (x, 0))
        x += layer.width
    return sheet.convert("RGB")


def _body_rows(template: Image.Image) -> tuple[int, int]:
    """The rows of the template that hold the figures (it is empty above and below)."""
    rows = np.nonzero((np.asarray(template.convert("L")) < 246).any(axis=1))[0]
    return max(int(rows[0]) - 12, 0), min(int(rows[-1]) + 12, template.height)


def overview(sheet_folder, log=print) -> Path:
    """parts_overview.jpg: the illustration, the turnaround, and per part its three views on the mannequin and
    cut out on a dark background, with the measured shifts written on. Made to be judged at a glance."""
    folder = Path(sheet_folder)
    data = parts.load(folder)
    state = json.loads((folder / "parts_gen.json").read_text(encoding="utf-8")) if (folder / "parts_gen.json").is_file() else {}
    template, cells = template3(folder)
    top, bottom = _body_rows(template)
    scale = 0.5
    wide, high = int(template.width * scale), int((bottom - top) * scale)
    label, pad, head = 300, 10, 46
    rows = [part for part in data["parts"] if part.get("on_body")]
    listed = [part for part in data["parts"] if not part.get("on_body")]
    planned = {}
    if (folder / PLAN_FILE).is_file():      # a sheet that was read has its words in the plan only
        try:
            planned = {part["id"]: part.get("words") for part in read_plan(folder)["parts"]}
        except (RuntimeError, ValueError, KeyError):
            planned = {}
    illustration = None
    for name in ("reference.png",):
        if (folder / "parts" / name).is_file():
            illustration = klein.flat(Image.open(folder / "parts" / name))
    top_high = high
    width = label + 2 * wide + 4 * pad
    height = head + 24 + top_high + 3 * pad + 24 + len(rows) * (high + pad) + 30 + 26 * (len(listed) + 2)
    sheet = Image.new("RGB", (width, height), (244, 245, 247))
    draw = ImageDraw.Draw(sheet)
    big, normal, small = _font(24, True), _font(17), _font(14)
    title = str(data.get("title") or folder.name)
    title_font = big
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", title):      # kana or kanji: Malgun Gothic draws them as empty boxes
        for name in ("YuGothB.ttc", "meiryob.ttc", "msgothic.ttc"):
            try:
                title_font = ImageFont.truetype(name, 24)
                break
            except OSError:
                pass
    draw.text((pad, 8), title, fill=(20, 24, 32), font=title_font)
    draw.text((pad + draw.textlength(title, font=title_font) + 12, 8), f"-  파츠별 삼면도 (빨간 글씨 = 한도 {SHIFT_LIMIT}px 초과 등, 다시 그려도 못 맞춘 것)", fill=(20, 24, 32), font=big)
    y = head + 24
    if illustration is not None:
        picture = illustration.copy()
        picture.thumbnail((label, top_high))
        sheet.paste(picture, (pad + (label - picture.width) // 2, y))
    record = state.get("turnaround", {})
    sided = [part for part in rows if part.get("side") in ("left", "right")]
    if (folder / "turnaround.png").is_file():
        composed = (folder / "turnaround_sides.png").is_file() and bool(sided)
        turn = Image.open(folder / ("turnaround_sides.png" if composed else "turnaround.png")).convert("RGB")
        turn = turn.crop((0, top, template.width, bottom)).resize((wide, high), Image.LANCZOS)
        sheet.paste(turn, (label + 2 * pad, y))
        text = "삼면도 (전체 의상을 한 번에 그린 것)"
        if sided:
            # klein draws both sides alike: say so where the turnaround is shown, and which parts are one-sided
            which = ", ".join(f"{part['id']} {'왼쪽' if part['side'] == 'left' else '오른쪽'}" for part in sided)
            draw.text((label + 2 * pad, y + high + 2), ("한쪽 파츠(" + which + ")가 있는 팔다리는 파츠 그림으로 바꿔 넣었습니다 (turnaround_sides.png). 그린 그대로는 turnaround.png."
                                                      if composed else "주의: 삼면도는 좌우를 같게 그린 것입니다. 한쪽 파츠(" + which + ")는 파츠 그림에서만 한쪽입니다."),
                      fill=(200, 30, 45), font=small)
        if record.get("check"):
            text += f"   어긋남: {shift_text(record['check'])}   seed {record.get('seed')}, {record.get('tries')}번 그림"
        draw.text((label + 2 * pad, y - 22), text, fill=(20, 24, 32) if record.get("check", {}).get("ok", True) else (200, 30, 45), font=small)
        for index, fault in enumerate(record.get("check", {}).get("faults", [])[:4]):
            draw.text((pad, y + top_high - 76 + index * 18), _wrap_words("삼면도: " + fault, small, label + pad, draw)[0], fill=(200, 30, 45), font=small)
    if rows:
        again = stacked(folder).crop((0, top, template.width, bottom)).resize((wide, high), Image.LANCZOS)
        sheet.paste(again, (label + wide + 3 * pad, y))
        draw.text((label + wide + 3 * pad, y - 22), "파츠를 다시 겹친 것 (3D 의상은 이 파츠들로 만들어집니다 - 왼쪽 삼면도와 비교)", fill=(20, 24, 32), font=small)
    y += top_high + 3 * pad + 24
    draw.text((label + 2 * pad, y - 22), "마네킹에 입힌 그림 (정면 · 측면 · 후면)", fill=(71, 85, 105), font=small)
    draw.text((label + wide + 3 * pad, y - 22), "마네킹을 뺀 그림 (어두운 배경: 구멍과 찌꺼기 확인용)", fill=(71, 85, 105), font=small)
    for part in rows:
        home = folder / "parts" / part["folder"]
        record = state.get("parts", {}).get(part["id"], {})
        draw.rectangle((pad, y, width - pad, y + high - 1), fill=(255, 255, 255))
        draw.text((pad + 8, y + 8), f"{part['id']}  {part.get('name_ko', '')}", fill=(15, 118, 110), font=_font(20, True))
        asked = [text for text in ({"left": "왼쪽만", "right": "오른쪽만"}.get(part.get("side")), f"길이 {part['length']}" if part.get("length") else None,
                                   f"색 {part['colour']}" if part.get("colour") not in (None, "keep") else None) if text]
        lines = _wrap_words(part.get("words") or planned.get(part["id"]) or part.get("name", ""), normal, label - 16, draw) + ([" [" + " · ".join(asked) + "]"] if asked else [])
        for index, line in enumerate(lines[:5]):
            draw.text((pad + 8, y + 40 + index * 22), line, fill=(30, 41, 59), font=normal)
        ty = y + 40 + min(len(lines), 5) * 22 + 10
        result = record.get("check")
        if result:
            for view, value in result["views"].items():
                bad = value["shift"] is not None and value["shift"] > SHIFT_LIMIT
                name = {"front": "정면", "left": "측면", "back": "후면"}[view]
                shown = "잴 수 없음" if value["shift"] is None else f"{value['shift']:.0f} px"
                if part.get("layers", {}).get(view, {}).get("guessed"):
                    shown += "  (추정해서 그린 면)"
                draw.text((pad + 8, ty), f"{name} 어긋남 {shown}", fill=(200, 30, 45) if bad else (30, 41, 59), font=normal)
                ty += 22
            draw.text((pad + 8, ty), f"회색 변화 {result['grey']:.0f}  ·  seed {record.get('seed')}  ·  {record.get('tries')}번 그림",
                      fill=(200, 30, 45) if result["grey"] > GREY_LIMIT and state.get("key") in (None, "grey") else (71, 85, 105), font=small)
            ty += 20
        for note in record.get("notes", []):
            for line in _wrap_words(note, small, label - 16, draw)[:5]:
                draw.text((pad + 8, ty), line, fill=(200, 30, 45), font=small)
                ty += 18
        layers = {view: Image.open(home / f"layer_{view}.png") for view in VIEWS if (home / f"layer_{view}.png").is_file()}
        fitted = len(layers) == len(VIEWS) and any((home / f"full_{view}.png").is_file() for view in VIEWS)
        if fitted:
            # side / length / colour changed the layers after the drawing: show what the 3D build gets, not the drawing
            picture = template.convert("RGBA")
            for view, (x0, _) in cells.items():
                picture.alpha_composite(layers[view].convert("RGBA"), (x0, 0))
            sheet.paste(picture.convert("RGB").crop((0, top, template.width, bottom)).resize((wide, high), Image.LANCZOS), (label + 2 * pad, y))
            draw.text((label + 2 * pad + 6, y + 4), "맞춤 후 (그린 그대로는 파츠 폴더의 on_body.png)", fill=(200, 30, 45), font=small)
        elif (home / part["on_body"]).is_file():
            picture = Image.open(home / part["on_body"]).convert("RGB").crop((0, top, template.width, bottom)).resize((wide, high), Image.LANCZOS)
            sheet.paste(picture, (label + 2 * pad, y))
        if len(layers) == len(VIEWS):
            picture = on_dark(layers).crop((0, top, template.width, bottom)).resize((wide, high), Image.LANCZOS)
            sheet.paste(picture, (label + wide + 3 * pad, y))
        y += high + pad
    y += 6
    draw.text((pad, y), "목록에만 있고 그리지 않은 것 (3D로 만들지 않음 / 뺀 것):", fill=(71, 85, 105), font=normal)
    for part in listed:
        y += 26
        why = "" if part.get("use", True) else "  [use: false]"
        draw.text((pad + 16, y), f"{part['id']}  {part.get('name_ko', '')}  -  {part.get('words') or planned.get(part['id']) or part.get('name', '')}{why}", fill=(71, 85, 105), font=normal)
    path = folder / "parts_overview.jpg"
    sheet.save(path, "JPEG", quality=90)
    log(f"한눈에 보기: {path}")
    return path


def _wrap_words(text: str, font, width: int, draw) -> list[str]:
    lines, line = [], ""
    for word in str(text).split():
        trial = (line + " " + word).strip()
        if draw.textlength(trial, font=font) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + ([line] if line else [])


# ---------------------------------------------------------------------------------------------------------
# 4. The turnaround and the part layers from an illustration

# {body} {light} {ground}: see tone() - the mannequin is grey on white or in a key colour.
KEEP3 = ("The three mannequins stay exactly as in image 1: same {light} bodies, same poses, same sizes, same positions, bald {body} heads "
         "without face or hair. {ground}")
KEEP1 = ("The mannequin stays exactly as in image 1: same {light} body, same pose, same size, same position in the frame, bald {body} head "
         "without face or hair. {ground}")
# The wording of the spike's E5 (work\klein_spike): the list of garments is what keeps parts from being forgotten.
# "never skin-coloured" (experiment P4): without it bare thighs between garments come out as skin, which the cut takes for cloth.
TURN_TEXT = ("Image 1 shows the same plain {body} mannequin three times: from the front, from the side and from behind. Dress all three in the complete outfit of "
             "the character in image 2: {outfit}. The same outfit on all three, each shown from its own direction (front, side, back). Only the clothes, "
             "not her hair or face. The three mannequins stay exactly as in image 1: same {body} bodies, same poses, same sizes, same positions, bald {body} "
             "heads. Bare parts of the body stay {body}, never skin-coloured. {ground}")
# One part (experiments P1-P1c, way "a3"): the bare template, the illustration, and the finished turnaround. From the
# illustration alone klein draws a generic garment of that kind; from the turnaround alone it copies half the outfit.
# With both, and the other parts named as unwanted, the part is the turnaround's own and (mostly) alone.
PART_TEXT = ("Image 1 shows the same plain {body} mannequin three times: from the front, from the side and from behind. Dress all three only in {part} of "
             "the character in image 2, each shown from its own direction (front, side, back), fitted to the body. Image 3 shows how the whole outfit "
             "sits on these mannequins: take only {part} from it. Nothing else: no {others}, no bra, no underwear, no hair, no skin colour; everywhere else the bare {body} "
             "mannequin shows. " + KEEP3)
STATE_FILE = "parts_gen.json"


def _state(folder: Path) -> dict:
    path = folder / STATE_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"parts": {}}


def _keep_state(folder: Path, state: dict) -> None:
    (folder / STATE_FILE).write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")


def folder_key(sheet_folder, pictures=None, wanted: str | None = None) -> str | None:
    """The mannequin's colour for this folder: None (grey) or a key of klein.KEYS. `wanted` (or the plan's "key")
    "auto": the one chosen before, else the key colour `pictures` have least of. Kept in parts_gen.json, because
    the turnaround and all the parts must be drawn over the same mannequin."""
    folder = Path(sheet_folder)
    state = _state(folder)
    if wanted is None:
        wanted = read_plan(folder).get("key", "auto") if (folder / PLAN_FILE).is_file() else "auto"
    if wanted == "auto":
        wanted = state.get("key") or (klein.pick_key(pictures) if pictures else "green")
    if state.get("key") != wanted:
        state["key"] = wanted
        _keep_state(folder, state)
    return None if wanted == "grey" else wanted


def _reference(illustration) -> Image.Image:
    """The illustration as klein is shown it: on white, about one megapixel, without the empty room around the figure."""
    picture = Image.open(illustration)
    if picture.mode in ("RGBA", "LA", "P"):
        picture = picture.convert("RGBA")
        box = picture.getchannel("A").point(lambda value: 255 if value > 8 else 0).getbbox()
        if box and (box[2] - box[0]) * (box[3] - box[1]) < 0.8 * picture.width * picture.height:
            picture = picture.crop((max(box[0] - 24, 0), max(box[1] - 24, 0), min(box[2] + 24, picture.width), min(box[3] + 24, picture.height)))
    return klein.fit_reference(picture)


# Kinds that are seen from every side: a turnaround that shows them in one view and not in another contradicts
# itself (shoes in the side and back views, bare feet in front), and every part copies whichever view klein follows.
ALL_ROUND = ("legwear", "footwear", "gloves")
_LENGTH = {"thighhighs": "thigh-high", "thighhigh": "thigh-high", "pantyhose": "pantyhose", "kneehighs": "knee-high", "kneehigh": "knee-high",
           "socks": "short", "sock": "short", "boots": "boots", "sandals": "low shoes", "shoes": "low shoes", "loafers": "low shoes"}


def _part_keys(part: dict) -> set[str]:
    """The garment keys (_GARMENTS) a part of the plan stands for: from its tags, else from its words."""
    keys = {read[0] for read in (_read_tag(tag) for tag in part.get("tags", [])) if read}
    if not keys:
        text = f" {part.get('short', '')} {part.get('words', '')} ".lower()
        for key, _, _, _, _, _, words in _GARMENTS:
            if any(re.search(rf"\b{re.escape(noun)}\b", text) or re.search(rf"\b{re.escape(word)}\b", text) for word, noun, _ in words):
                keys.add(key)
    return keys


def turn_views(picture: Image.Image, cells: dict, data: dict, settings: dict) -> dict:
    """What the tagger sees in each view of a turnaround (the mannequin grey on white), set against the plan:
    {"seen": {part id: [views in which a tag names the part]}, "length": {part id: {view: word}},
     "faults": [Korean sentences], "count": number of faults}.

    Only what the tagger is reliable for is called a fault: an all-round part (legwear, footwear, gloves and
    sleeves) that some views show and others do not, such a part in no view at all, and legwear or footwear whose
    length differs between the views. (Small things - a clasp, a ribbon - it misses in good pictures too.)"""
    import tempfile

    names = {"front": "정면", "left": "측면", "back": "후면"}
    found = {}
    with tempfile.TemporaryDirectory() as temp:
        for view, (x0, x1) in cells.items():
            path = Path(temp) / f"{view}.png"
            picture.crop((x0, 0, x1, picture.height)).save(path)
            found[view] = sheet_gen.tags(path, settings, threshold=0.2, log=lambda text: None)
    out = {"seen": {}, "length": {}, "faults": [], "tags": found}
    for part in built_parts(data):
        keys = _part_keys(part)
        if not keys:
            continue
        where, length = [], {}
        for view, view_tags in found.items():
            reads = [read for read in (_read_tag(tag) for tag in view_tags) if read and read[0] in keys]
            if reads:
                where.append(view)
                words = [_LENGTH[read[1]] for read in reads if read[1] in _LENGTH]
                if words:
                    length[view] = words[0]
        out["seen"][part["id"]] = where
        out["length"][part["id"]] = length
        if part["kind"] not in ALL_ROUND:
            continue
        label = f"{part['id']} {part.get('name_ko', part['words'])}"
        if not where:
            out["faults"].append(f"{label}: 삼면도 어느 면에서도 보이지 않습니다.")
        elif len(where) < len(found):
            out["faults"].append(f"{label}: {', '.join(names[view] for view in found if view not in where)}에는 없고 "
                                 f"{', '.join(names[view] for view in where)}에만 있습니다.")
        shared = any(other is not part and other["kind"] == part["kind"] for other in built_parts(data))
        if len(set(length.values())) > 1 and (part.get("side") or "both") == "both" and not shared:
            out["faults"].append(f"{label}: 면마다 길이가 다릅니다 (" + ", ".join(f"{names[view]} {word}" for view, word in length.items()) + ").")
    out["count"] = len(out["faults"])
    return out


def turnaround(illustration, sheet_folder, *, seed: int = 1, tries: int = TRIES, options: dict | None = None, settings: dict | None = None,
               log=print) -> dict:
    """The whole outfit on the three mannequins -> turnaround.png; returns its record (seed, tries, check).

    With `settings` (the tagger): each try is also read by the tagger view by view (turn_views), a picture whose
    views contradict each other is drawn again like one whose mannequin moved, and what the kept picture still
    has wrong is written into its record ("faults") and shown in red on the overview.

    Drawn again with the next seed while a view's mannequin has moved more than SHIFT_LIMIT. The mannequin's grey is
    not judged here: klein darkens the body of a fully dressed figure in every picture, and this one is not cut."""
    folder = Path(sheet_folder)
    data = read_plan(folder)
    template, cells = template3(folder)
    key = folder_key(folder, Image.open(illustration))
    instruction = TURN_TEXT.format(outfit=outfit_words(data), **tone(key))
    log(f"삼면도(전체 의상)를 그립니다. 마네킹 색: {key or 'grey'}")
    judge = None
    if settings and (Path(settings.get("tagger_dir", "")) / "model.onnx").is_file():
        def judge(picture, result):
            views = turn_views(seen(template, picture, key), cells, data, settings)
            result["faults"] = views["faults"]
            result["seen"] = views["seen"]
            for fault in views["faults"]:
                log(f"    태거: {fault}")
            return result["ok"] and not views["faults"], result["score"] + 3.0 * views["count"]
    picture, record = draw_checked(instruction, [shown(template, key), _reference(illustration)], template, cells, key=key, seed=seed, tries=tries,
                                   options=options, judge=judge, grey_limit=None, log=log, what="삼면도")
    seen(template, picture, key).save(folder / "turnaround.png")
    if key:
        picture.save(folder / "turnaround_key.png")
    state = _state(folder)
    state["illustration"] = str(illustration)
    state["turnaround"] = record
    _keep_state(folder, state)
    if record["check"]["shift"] > SHIFT_LIMIT:
        log(f"  주의: {tries}번 그려도 마네킹이 한도({SHIFT_LIMIT}px) 안에 들어오지 않았습니다. 가장 나은 그림을 남깁니다 ({shift_text(record['check'])}).")
    if record["check"].get("faults"):
        log("  주의: 삼면도의 면들이 서로 다릅니다. 파츠는 이 그림을 보고 그리므로 같은 문제가 파츠에도 생길 수 있습니다: " + " / ".join(record["check"]["faults"]))
    return record


def _cloth_share(template: Image.Image, layers: dict[str, Image.Image], cells: dict) -> dict[str, float]:
    """Per view, the cut cloth's area as a share of the mannequin's area."""
    out = {}
    for view, (x0, x1) in cells.items():
        body = (np.asarray(template.crop((x0, 0, x1, template.height)).convert("L")) < 246).sum()
        out[view] = float((np.asarray(layers[view].getchannel("A")) > 128).sum() / max(body, 1))
    return out


# Where on the body a kind of part may be, as (from, to) in shares of the figure's height (0 = top of the head,
# 1 = soles). Cloth of a "boots" picture at chest height is another part that came along. Wide on purpose; kinds
# that can be anywhere (neckwear: a scarf may hang to the knees; frill, accessory, dress, bodysuit) are not judged.
_BANDS = {"footwear": (0.66, 1.0), "legwear": (0.42, 1.0), "gloves": (0.14, 0.62), "skirt": (0.36, 0.90), "bottom": (0.36, 1.0), "top": (0.08, 0.70)}
SMALL_KINDS = ("neckwear", "accessory")


def _least(kind: str) -> float:
    """The share of the mannequin's area under which a view counts as "the part is not there". A choker or a neck
    ribbon is a real part at a seventh of a percent: with one limit for all, every picture of sample_b's choker was
    called empty and drawn four times."""
    return 0.0005 if kind in SMALL_KINDS else 0.002


STRAY_LIMIT = 0.15      # this share of a part's cloth outside its band: something else is on


def _stray(kind: str, layers: dict[str, Image.Image]) -> dict[str, float]:
    """Per view, the share of the cut cloth that lies outside the band of the body this kind of part belongs to."""
    band = _BANDS.get(kind)
    out = {}
    if band is None:
        return out
    for view, layer in layers.items():
        alpha = np.asarray(layer.getchannel("A")) > 128
        rows = alpha.sum(axis=1).astype(np.float64)
        if rows.sum() < 1:
            continue
        top, bottom = _FIGURE_ROWS.get(layer.height, (int(layer.height * 0.06), int(layer.height * 0.97)))
        y0, y1 = int(top + band[0] * (bottom - top)), int(top + band[1] * (bottom - top)) + 12
        out[view] = float(1.0 - rows[max(y0, 0):y1].sum() / rows.sum())
    return out


_FIGURE_ROWS: dict[int, tuple[int, int]] = {}     # picture height -> (top, bottom) row of the figure; filled by template3


# ---- what in a part's picture is another part ---------------------------------------------------------------
# klein leaves other pieces on in about one part picture of three (the neckerchief with the jacket, a stocking with
# the leotard). Nothing in one picture says so; the other parts' pictures do: where two parts' layers show the
# same colour at the same place, one of them is carrying the other's cloth. (A leotard under a jacket overlaps
# too, but black under blue is not the same colour.)
LEAK_COLOUR = 46        # two layers "show the same" where their blurred colours differ by less than this
MAJOR_KINDS = ("dress", "top", "bodysuit", "skirt", "bottom")
BOTH_SHARE = 0.35
LEAK_LIMIT = 0.06       # a part whose layer is this much another part's cloth in some view is drawn again


def _apart(plan_parts) -> set:
    """Pairs of part ids that can never share cloth: one is worn on the wearer's left only, the other on the right
    only. Both are DRAWN on both sides (klein cannot do otherwise) and so lie on each other until fit_parts keeps
    one side of each - the leak pass must not take a left stocking and a right knee sock for one another."""
    sided = [(part["id"], part.get("side")) for part in plan_parts if part.get("side") in ("left", "right")]
    return {frozenset((a, b)) for a, side_a in sided for b, side_b in sided if a != b and side_a != side_b}


def leaks(layers: dict[str, dict[str, Image.Image]], kinds: dict[str, str] | None = None, apart: set | None = None) -> dict[str, dict[str, list[dict]]]:
    """{part id: {view: [{"owner": id, "share": of this part's cloth in the view, "mask": bool array, "why": str}]}}
    for cut layers {part id: {view: RGBA}}: the regions a part's layer shares with another part's, where the other
    part is the owner. The owner of a shared region is the part that has cloth at that height in more views (a real
    part goes round the body, a leak usually shows in one or two views), then - only when the region is a large share of both
    layers - a main garment before a small piece (`kinds`: {part id: kind}), then the part of which it is the larger share.
    `apart`: pairs (frozensets of two ids) that are not compared (_apart)."""
    from scipy import ndimage

    ids = list(layers)
    alpha = {part: {view: np.asarray(layer.getchannel("A")) > 128 for view, layer in layers[part].items()} for part in ids}
    colour = {part: {view: np.asarray(layer.convert("RGB").filter(ImageFilter.BoxBlur(3))).astype(np.int16) for view, layer in layers[part].items()} for part in ids}
    out: dict[str, dict[str, list[dict]]] = {}
    for index, first in enumerate(ids):
        for second in ids[index + 1:]:
            if apart and frozenset((first, second)) in apart:
                continue
            for view in alpha[first]:
                if view not in alpha[second]:
                    continue
                both = alpha[first][view] & alpha[second][view]
                if both.sum() < 60:
                    continue
                same = both & (np.abs(colour[first][view] - colour[second][view]).max(axis=2) < LEAK_COLOUR)
                same = ndimage.binary_opening(same, iterations=2)
                area = int(same.sum())
                if area < 150:
                    continue
                rows = np.nonzero(same.any(axis=1))[0]
                y0, y1 = max(int(rows[0]) - 8, 0), int(rows[-1]) + 9
                score = {}
                for part in (first, second):
                    there = sum(1 for other in alpha[part] if alpha[part][other][y0:y1].sum() >= 0.3 * area)
                    score[part] = (there, False, area / max(int(alpha[part][view].sum()), 1))
                # Shared cloth that is a large share of BOTH layers: one picture holds the other part whole (sample_b's rope
                # strap drawn with the entire skirt). Then the main garment owns it. Otherwise the larger share decides
                # (sample_c: the neckerchief in the jacket's picture is all of the neckerchief and a fifth of the jacket).
                if min(score[first][2], score[second][2]) >= BOTH_SHARE:
                    for part in (first, second):
                        score[part] = (score[part][0], (kinds or {}).get(part) in MAJOR_KINDS, score[part][2])
                owner = max((first, second), key=lambda part: score[part])
                guest = second if owner == first else first
                share = area / max(int(alpha[guest][view].sum()), 1)
                if share < 0.02:
                    continue
                mask = alpha[guest][view] & ndimage.binary_dilation(same, iterations=4)
                out.setdefault(guest, {}).setdefault(view, []).append(
                    {"owner": owner, "share": float(share), "mask": mask,
                     "why": f"views with cloth at that height {score[guest][0]} vs {score[owner][0]}, share of own layer {score[guest][2]:.2f} vs {score[owner][2]:.2f}"})
    return out


def _keep_part(folder: Path, part: dict, index: int, picture: Image.Image, template: Image.Image, cells: dict, key: str | None = None) -> tuple[str, dict, dict]:
    """Writes one part's pictures (on the mannequins, cut per view, trimmed for the breakdown sheet); returns its
    folder name, the views of parts.json and the cloth share per view."""
    name = f"{part['id']}_{part.get('slug') or 'part'}"
    home = folder / "parts" / name
    home.mkdir(parents=True, exist_ok=True)
    seen(template, picture, key).save(home / "on_body.png")
    if key:
        picture.save(home / "on_body_key.png")
    layers = cut_views(template, picture, cells, key)
    return name, _write_layers(home, layers), _cloth_share(template, layers, cells)


def _write_layers(home: Path, layers: dict[str, Image.Image], fitted: bool = False) -> dict:
    """layer_<view>.png and the trimmed front|side|back.png of one part; the views of parts.json.
    `fitted` False: these are layers as drawn - what fit_parts kept of older ones (full_<view>.png) is out of date."""
    views = {}
    for view in VIEWS:
        if not fitted:
            (home / f"full_{view}.png").unlink(missing_ok=True)
        layers[view].save(home / f"layer_{view}.png")
        trimmed = _trim(layers[view])
        target = home / f"{PART_VIEW[view]}.png"
        if trimmed is None:
            target.unlink(missing_ok=True)
            continue
        trimmed[0].save(target)
        views[PART_VIEW[view]] = {"file": target.name, "guessed": view != "front", "count": 1, "caption": "",
                                  "size": list(trimmed[0].size), "layer": f"layer_{view}.png", "layer_box": trimmed[1]}
    return views


def part_layers(illustration, sheet_folder, *, only=None, seed: int = 1, tries: int = TRIES, options: dict | None = None, log=print) -> Path:
    """One registered three-view layer per part of parts_plan.json that is used and built -> parts\\NN_slug\\ and
    parts\\parts.json (the format of parts.py). `only`: ids to draw (again); the others are kept as they are.

    Each part is drawn alone on the three mannequins from the illustration and the turnaround (PART_TEXT), measured
    and re-rolled like the turnaround, here with the grey judged too (the mannequin is cut away afterwards), and with one more
    condition: the part has to be there in all three views (klein sometimes draws nothing, or white on white)."""
    folder = Path(sheet_folder)
    data = read_plan(folder)
    template, cells = template3(folder)
    reference = _reference(illustration)
    if not (folder / "turnaround.png").is_file():
        raise RuntimeError(f"{folder / 'turnaround.png'} 가 없습니다. 파츠는 삼면도를 보고 그리므로 먼저 삼면도를 만드세요 (parts_gen.turnaround).")
    key = folder_key(folder, Image.open(illustration))
    whole = Image.open(folder / ("turnaround_key.png" if key else "turnaround.png")).convert("RGB")
    wanted = built_parts(data)
    state = _state(folder)
    state["illustration"] = str(illustration)
    (folder / "parts").mkdir(parents=True, exist_ok=True)
    klein.flat(Image.open(illustration)).save(folder / "parts" / "reference.png")
    entries = []
    for index, part in enumerate(data["parts"], 1):
        entry = {"id": part["id"], "folder": f"{part['id']}_{part.get('slug') or 'part'}", "name": part["words"], "name_ko": part.get("name_ko", part["words"]),
                 "kind": part["kind"], "place": parts.PLACES.get(part["kind"], "unknown"), "views": {}, "notes": [],      # the plan's notes are for whoever corrects the plan, not for the sheet
                 "refs": [], "scale": 1.0, "use": bool(part.get("use", True) and part.get("build", True)), "words": part["words"],
                 "build": bool(part.get("build", True)), "layer": part.get("layer", 4), **part_keys(part)}
        entries.append(entry)
        if not entry["use"]:
            continue
        home = folder / "parts" / entry["folder"]
        if only is not None and part["id"] not in only and (home / "on_body.png").is_file():
            old = next((item for item in _old_entries(folder) if item.get("id") == part["id"]), None)
            if old:
                entry.update(views=old.get("views", {}), on_body=old.get("on_body", "on_body.png"))
                continue
        log(f"파츠 {part['id']} {part.get('name_ko', '')} ({part['words']})")

        def judge(picture, result, part=part):
            layers = cut_views(template, picture, cells, key)
            share = _cloth_share(template, layers, cells)
            result["cloth"] = {view: round(value, 4) for view, value in share.items()}
            missing = [view for view, value in share.items() if value < _least(part["kind"])]
            result["missing"] = missing
            stray = _stray(part["kind"], layers)
            result["stray"] = {view: round(value, 2) for view, value in stray.items()}
            elsewhere = [view for view, value in stray.items() if value > STRAY_LIMIT]
            result["elsewhere"] = elsewhere
            return result["ok"] and not missing and not elsewhere, result["score"] + 20.0 * len(missing) + 10.0 * len(elsewhere)

        picture, record = draw_checked(_part_text(part, wanted, key), [shown(template, key), reference, whole],
                                       template, cells, key=key, seed=seed, tries=tries, options=options, judge=judge, log=log, what=f"파츠 {part['id']}")
        _, views, _ = _keep_part(folder, part, index, picture, template, cells, key)
        notes = []
        if record["check"].get("missing"):
            names = {"front": "정면", "left": "측면", "back": "후면"}
            notes.append("그림에 파츠가 거의 없습니다: " + ", ".join(names[view] for view in record["check"]["missing"]))
        if record["check"].get("elsewhere"):
            names = {"front": "정면", "left": "측면", "back": "후면"}
            notes.append("이 파츠가 있을 자리 밖에도 옷이 그려졌습니다 (다른 파츠가 섞였을 수 있음): " + ", ".join(names[view] for view in record["check"]["elsewhere"]))
        if record["check"]["shift"] > SHIFT_LIMIT:
            notes.append(f"마네킹이 {record['check']['shift']:.0f}px 어긋났습니다 (한도 {SHIFT_LIMIT}px).")
        if not key and record["check"]["grey"] > GREY_LIMIT:
            notes.append("마네킹 색이 변해 잘라낸 그림에 몸이 섞여 있을 수 있습니다.")
        record["notes"] = notes
        entry.update(views=views, on_body="on_body.png", check=record["check"], seed=record["seed"])
        if part["kind"] in ("legwear", "footwear", "gloves") and entry["side"] == "both":
            for view in entry["views"].values():
                view["count"] = 2
        state["parts"][part["id"]] = record
        _keep_state(folder, state)
    title = str(data.get("title") or "").strip() or Path(str(illustration)).stem
    parts.save(folder, {"version": parts.VERSION, "title": title, "source": {"kind": "illustration", "file": Path(str(illustration)).name}, "parts": entries})
    return folder / "parts" / "parts.json"


FILL_REACH = 48         # pixels: a place cut out of a part is filled from the part's own cloth at most this far away


def _cut_or_fill(layer: Image.Image, mask: np.ndarray, fill: bool) -> tuple[Image.Image, int, int]:
    """A part's layer without the cloth in `mask` (another part's, painted into this part's picture); returns the
    layer and the pixels (cut away, filled).

    `fill`: the other part is worn OVER this one. Then this part goes on under it, and where the masked place lies
    inside the part - its own cloth above and below, or left and right, and not far - it is filled with the
    nearest colour of the part instead of being left as a hole (a dress whose waist the scarf's band was cut out
    of was two pieces, and the body showed with the scarf switched off). The fill is a guess: plain colour, no print."""
    from scipy import ndimage

    pixels = np.asarray(layer).copy()
    cloth = pixels[..., 3] > 128
    mask = mask & cloth
    rest = cloth & ~mask
    inside = np.zeros_like(mask)
    if fill and rest.sum() >= 200 and mask.any():
        above = np.maximum.accumulate(rest, axis=0)
        below = np.maximum.accumulate(rest[::-1], axis=0)[::-1]
        left = np.maximum.accumulate(rest, axis=1)
        right = np.maximum.accumulate(rest[:, ::-1], axis=1)[:, ::-1]
        distance, nearest = ndimage.distance_transform_edt(~rest, return_indices=True)
        inside = mask & ((above & below) | (left & right)) & (distance <= FILL_REACH)
        pixels[inside, :3] = pixels[nearest[0][inside], nearest[1][inside], :3]
        pixels[inside, 3] = 255
    gone = mask & ~inside
    pixels[gone, 3] = 0
    return Image.fromarray(pixels, "RGBA"), int(gone.sum()), int(inside.sum())


def _part_text(part: dict, wanted: list[dict], key: str | None, never: list[str] = ()) -> str:
    """The instruction for one part. `never`: ids of parts that came along in an earlier picture - named first and once more."""
    others = sorted((other for other in wanted if other["id"] != part["id"]), key=lambda other: other["id"] not in never)
    names = list(dict.fromkeys(other.get("short") or other["words"] for other in others)) or ["other clothes"]
    text = PART_TEXT.format(part="the " + drawn_words(part), others=", no ".join(names), **tone(key))
    extra = [other.get("short") or other["words"] for other in others if other["id"] in never]
    if extra:
        text += " Do not draw the " + " or the ".join(extra) + "."
    return text


def _worst_leak(found: dict, part: str) -> float:
    return max((sum(item["share"] for item in items) for items in found.get(part, {}).values()), default=0.0)


def settle_leaks(illustration, sheet_folder, *, tries: int = 3, options: dict | None = None, log=print) -> dict:
    """Second pass over the part layers of part_layers: finds what in one part's picture is another part (leaks),
    draws the parts that carry more than LEAK_LIMIT of someone else's cloth again (other seeds, the unwanted part
    named), keeps the cleanest, and cuts what is still shared out of the layers of the part it does not belong to.
    Returns {part id: {"before": share, "after": share, "removed": {view: share}}}.

    What it cannot give back: where a leaked piece was painted over the part itself (a neckerchief on the
    jacket's chest), cutting it out leaves a hole in the part. The part's note says so."""
    folder = Path(sheet_folder)
    plan_data = read_plan(folder)
    template, cells = template3(folder)
    key = folder_key(folder, Image.open(illustration))
    reference = _reference(illustration)
    whole = Image.open(folder / ("turnaround_key.png" if key else "turnaround.png")).convert("RGB")
    wanted = built_parts(plan_data)
    by_id = {part["id"]: part for part in plan_data["parts"]}
    data = parts.load(folder)
    state = _state(folder)
    entries = {entry["id"]: entry for entry in data["parts"] if entry.get("on_body") and entry.get("use", True)}
    bases = {view: template.crop((x0, 0, x1, template.height)) for view, (x0, x1) in cells.items()}

    def _rid(cut: dict) -> dict:
        # The same slivers of the body's edge and the same bra on the side view sit in several parts' pictures and
        # would count as cloth they share (sample_b's boots "carried" four parts): taken out before parts are compared.
        out = {}
        for view in VIEWS:
            out[view] = clean_view(view, cut[view], out.get("front"), None, bases, "")[0]
        return out

    layers = {}
    for part, entry in entries.items():
        raw = Image.open(folder / "parts" / entry["folder"] / ("on_body_key.png" if key else "on_body.png")).convert("RGB")
        layers[part] = _rid(cut_views(template, raw, cells, key))
    kinds = {part: entry.get("kind", "") for part, entry in entries.items()}
    apart = _apart(plan_data["parts"])
    found = leaks(layers, kinds, apart)
    report = {part: {"before": round(_worst_leak(found, part), 3)} for part in entries}
    names = {"front": "정면", "left": "측면", "back": "후면"}
    for part in sorted(entries, key=lambda part: -_worst_leak(found, part)):
        found = leaks(layers, kinds, apart)
        before = _worst_leak(found, part)
        if before <= LEAK_LIMIT or part not in by_id:
            continue
        never = sorted({item["owner"] for items in found[part].values() for item in items})
        log(f"파츠 {part} {entries[part].get('name_ko', '')}: 다른 파츠({', '.join(never)})가 {before:.0%} 섞여 있어 다시 그립니다.")
        instruction = _part_text(by_id[part], wanted, key, never)
        best = None
        for attempt in range(tries):
            seed = 101 + attempt
            raw = klein.edit(instruction, [shown(template, key), reference, whole], template.size, seed, options=options)
            result = check(template, seen(template, raw, key), cells, None if key else GREY_LIMIT)
            trial = dict(layers)
            trial[part] = _rid(cut_views(template, raw, cells, key))
            share = _cloth_share(template, trial[part], cells)
            leak = _worst_leak(leaks(trial, kinds, apart), part)
            fine = result["ok"] and min(share.values()) >= _least(kinds.get(part, ""))
            log(f"  파츠 {part} seed {seed}: {shift_text(result)}, 섞임 {leak:.0%}{' - 통과' if fine and leak <= LEAK_LIMIT else ''}")
            if fine and leak < before and (best is None or leak < best[0]):
                best = (leak, raw, result, seed, trial[part])
            if fine and leak <= LEAK_LIMIT:
                break
        if best is None:
            continue
        leak, raw, result, seed, cut = best
        layers[part] = cut
        index = next(i for i, item in enumerate(plan_data["parts"], 1) if item["id"] == part)
        _, views, _ = _keep_part(folder, by_id[part], index, raw, template, cells, key)
        _carry_counts(entries[part], views)
        entries[part].update(views=views, check=result, seed=seed)
        record = state["parts"].setdefault(part, {})
        record.update(seed=seed, check=result, instruction=instruction, tries=record.get("tries", 0) + attempt + 1, notes=[])
    found = leaks(layers, kinds, apart)
    rank = {part: int(entry.get("layer") or 4) for part, entry in entries.items()}
    for part, entry in entries.items():
        removed, filled = {}, {}
        for view, items in found.get(part, {}).items():
            total = max(int((np.asarray(layers[part][view].getchannel("A")) > 128).sum()), 1)
            cut = mended = 0
            for item in items:
                layers[part][view], gone, inside = _cut_or_fill(layers[part][view], item["mask"], rank[part] < rank.get(item["owner"], 0))
                cut, mended = cut + gone, mended + inside
            if cut:
                removed[view] = round(cut / total, 3)
            if mended:
                filled[view] = round(mended / total, 3)
        report[part].update(after=round(_worst_leak(found, part), 3), removed=removed, filled=filled)
        record = state["parts"].setdefault(part, {})
        # Said once: a second pass over the same folder used to write the same sentence again.
        record["notes"] = [note for note in record.get("notes", []) if not note.startswith("다른 파츠(")]
        if removed or filled:
            views = _write_layers(folder / "parts" / entry["folder"], layers[part])
            _carry_counts(entry, views)
            entry["views"] = views
            owners = sorted({item["owner"] for items in found[part].values() for item in items})
            note = f"다른 파츠({', '.join(owners)})가 같이 그려진 부분: "
            if removed:
                note += "잘라냄 " + ", ".join(f"{names[view]} {value:.0%}" for view, value in removed.items()) + ". "
            if filled:
                note += "그 파츠 밑에 깔리는 자리는 이 파츠의 색으로 메움 (추정) " + ", ".join(f"{names[view]} {value:.0%}" for view, value in filled.items()) + "."
            record["notes"].append(note.strip())
        record["leak"] = report[part]
    _keep_state(folder, state)
    parts.save(folder, data)
    return report


# ---- rules for what no other part explains (run after settle_leaks) -------------------------------------------
# Seen in the first runs of the three test characters:
#  * klein covers the breast of the SIDE mannequin with a bra when the part is nothing for the chest (sleeves,
#    stockings, a collar, boots): a blob on the side view's breast while the front view shows nothing on the chest.
#  * a side or back view that reaches lower than the front view (a white skirt flare under the cropped shirt).
#  * thin dark slivers of the mannequin's outline next to white cloth.
#  * a view with nothing in it, or a view of which the rules above (or the leak pass) took most away.
# The first three are cut by rule; the last is drawn again for that view alone.
#  * (repair stage) a garment nobody wears: a red bra in the skirt's picture, a bikini bottom with the rope strap.
#    No other part owns it, so the leak pass cannot see it. Two rules: a wide blob outside the band of the body
#    the part's kind belongs to (_BANDS), and cloth at a height where neither of the part's other views shows any
#    while the turnaround shows bare body there.
EXTENT_KINDS = ("top", "skirt", "bottom", "legwear", "footwear")
EXTENT_REACH = 0.05     # share of the figure's height a side or back view may reach beyond the front view's rows
SLIVER_WIDTH = 12.0     # a detached grey piece thinner than this (area / longest side), unlike the part's colour: the body's edge, not cloth
LOST_LIMIT = 0.3        # a view that lost this share of its cloth to the rules is drawn again
ODD_EXTENT = 0.08       # share of the figure's height by which one view's top or bottom may differ from the two others that agree
ODD_COLOUR = 90.0       # mean colour distance (0-255 per channel, summed) from both other views that marks a view as another garment


def _figure(template_view: Image.Image):
    """(mask, top row, bottom row, centre column) of one view of the grey template."""
    mask = np.asarray(template_view.convert("L")) < 246
    rows = np.nonzero(mask.any(axis=1))[0]
    top, bottom = int(rows[0]), int(rows[-1])
    neck = top + int(0.13 * (bottom - top))
    columns = np.nonzero(mask[neck])[0]
    return mask, top, bottom, int(columns.mean()) if len(columns) else mask.shape[1] // 2


def _row_bins(layer: Image.Image, base: Image.Image, bins: int = 200) -> np.ndarray | None:
    """Which heights of the figure (0 = top of the head, 1 = soles, in `bins` steps) a cut view has cloth at."""
    alpha = np.asarray(layer.getchannel("A")) > 128
    rows = np.nonzero(alpha.sum(axis=1) >= 3)[0]
    if not len(rows):
        return None
    _, top, bottom, _ = _figure(base)
    out = np.zeros(bins, dtype=bool)
    out[np.clip(((rows - top) * bins / max(bottom - top, 1)).astype(int), 0, bins - 1)] = True
    return out


def clean_view(view: str, layer: Image.Image, front: Image.Image | None, turn: Image.Image | None, bases: dict[str, Image.Image], kind: str = "",
               others: dict[str, Image.Image] | None = None, skin: bool = False) -> tuple[Image.Image, dict[str, float]]:
    """One cut view of a part with what the rules above name taken out; {"bra" | "beyond" | "band" | "invented" |
    "sliver": share of the view's cloth removed}. `front`: the part's front layer (for the bra rule), `turn`: the
    turnaround's cut layer of this view and `others`: the part's other views {view: layer} (both for the
    "invented" rule; without them it is not applied), `bases`: the grey template per view, `skin`: take skin-coloured
    patches out (see _no_skin_words)."""
    from scipy import ndimage

    pixels = np.asarray(layer).copy()
    cloth = pixels[..., 3] > 128
    total = int(cloth.sum())
    removed = {}
    if total < 30:
        return layer, removed
    mask, top, bottom, centre = _figure(bases[view])
    tall = bottom - top
    gone = np.zeros_like(cloth)
    # 1. the bra on the side view. The side mannequin faces left (template view "left"), so the breast is the
    #    left part of the silhouette at chest height.
    if view == "left" and front is not None:
        y0, y1 = top + int(0.17 * tall), top + int(0.31 * tall)
        _, ftop, fbottom, fcentre = _figure(bases["front"])
        ftall = fbottom - ftop
        chest = np.asarray(front)[ftop + int(0.17 * ftall):ftop + int(0.31 * ftall), max(fcentre - int(0.07 * ftall), 0):fcentre + int(0.07 * ftall), 3] > 128
        if chest.mean() < 0.05:
            breast = np.zeros_like(cloth)
            for y in range(y0, y1):
                columns = np.nonzero(mask[y])[0]
                if len(columns):
                    breast[y, max(int(columns[0]) - 14, 0):int(columns[0] + 0.42 * (columns[-1] - columns[0]))] = True
            # Pixel by pixel, not by connected piece: the bra usually touches the sleeve or strap that belongs.
            blob = ndimage.binary_opening(cloth & breast, iterations=3)
            if blob.sum() >= 150:
                gone |= ndimage.binary_dilation(blob, iterations=5) & cloth & breast
                removed["bra"] = round(float(gone.sum()) / total, 3)
    # 2. lower (or higher) than the front view shows the part. Only for kinds that sit in one band of the body;
    #    sleeves, scarves, capes and dresses may well be longer behind. (Tried and dropped: cutting whatever lies
    #    where the turnaround shows bare body - the turnaround's own views disagree too often: knee socks in its
    #    front view, thigh-highs in its side view, and the rule then ate 30-60 % of good socks, boots and bandages.)
    if view != "front" and front is not None and kind in EXTENT_KINDS:
        _, ftop, fbottom, _ = _figure(bases["front"])
        rows = np.nonzero((np.asarray(front)[..., 3] > 128).sum(axis=1) >= 3)[0]
        if len(rows) and (np.asarray(front)[..., 3] > 128).sum() >= 0.3 * total:
            reach = int(EXTENT_REACH * (bottom - top))
            y0 = top + int((rows[0] - ftop) * tall / max(fbottom - ftop, 1)) - reach
            y1 = top + int((rows[-1] - ftop) * tall / max(fbottom - ftop, 1)) + reach
            beyond = cloth & ~gone
            beyond[max(y0, 0):y1] = False
            if beyond.sum() >= 150:
                removed["beyond"] = round(float(beyond.sum()) / total, 3)
                gone |= beyond
    # 2b. a wide blob outside the band of the body this kind of part belongs to (the red bra of a skirt, a top on a
    #     boots picture). Thin things survive - suspenders, garter straps: only what is left after four pixels are
    #     worn off all round is taken.
    band = _BANDS.get(kind)
    if band is not None:
        outside = cloth & ~gone
        outside[max(top + int(band[0] * tall), 0):top + int(band[1] * tall) + 12] = False
        blob = ndimage.binary_opening(outside, iterations=4)
        if blob.sum() >= 150:
            cut = ndimage.binary_dilation(blob, iterations=7) & outside
            removed["band"] = round(float(cut.sum()) / total, 3)
            gone |= cut
    # 2c. cloth at a height where neither other view of this part has any, and where the turnaround shows bare
    #     body: no view of anything agrees with it. (The turnaround alone is not enough - see rule 2.)
    if turn is not None and others:
        mine = _row_bins(Image.fromarray(np.dstack([pixels[..., :3], (cloth & ~gone) * np.uint8(255)]), "RGBA"), bases[view])
        theirs = [_row_bins(other, bases[name]) for name, other in others.items() if name != view]
        theirs = [bins for bins in theirs if bins is not None]
        if mine is not None and len(theirs) == 2:
            near = ndimage.binary_dilation(theirs[0] | theirs[1], iterations=6)      # 3 % of the height either way
            lonely = np.nonzero(mine & ~near)[0]
            if len(lonely):
                rows = np.zeros(cloth.shape[0], dtype=bool)
                for index in lonely:
                    rows[top + int(index * tall / 200):top + int((index + 1) * tall / 200) + 1] = True
                there = cloth & ~gone & rows[:, None]
                bare = np.asarray(turn.getchannel("A")) <= 128
                invented = there & bare
                if invented.sum() >= 150 and invented.sum() >= 0.6 * there.sum():
                    removed["invented"] = round(float(invented.sum()) / total, 3)
                    gone |= there
    # 2d. skin. klein paints the bare thigh above a stocking or the belly under a cropped shirt in skin colour now
    #     and then, whatever the instruction says; the colour cut takes it for cloth. Light, weakly saturated orange-
    #     pink is taken out unless the part's own words name such a colour (`skin` False).
    if skin:
        value = pixels[..., :3].astype(np.float32) / 255.0
        hue, saturation, high = klein._hue_saturation(value)
        tone_ = ((hue <= 32.0) | (hue >= 345.0)) & (saturation >= 0.10) & (saturation <= 0.42) & (high >= 0.78)
        patch = ndimage.binary_opening(cloth & ~gone & tone_, iterations=2)
        if patch.sum() >= 150:
            patch = ndimage.binary_dilation(patch, iterations=3) & cloth
            removed["skin"] = round(float(patch.sum()) / total, 3)
            gone |= patch
    # 3. slivers of the outline
    rest = cloth & ~gone
    labels, count = ndimage.label(rest)
    if count >= 1:
        sizes = ndimage.sum(rest, labels, range(1, count + 1))
        slivers = np.zeros_like(cloth)
        for index, box in enumerate(ndimage.find_objects(labels), 1):
            size = sizes[index - 1]
            if size > 6000:
                continue
            longest = max(box[0].stop - box[0].start, box[1].stop - box[1].start)
            colour = np.median(pixels[labels == index][:, :3].astype(np.float32), axis=0)
            # the mannequin's shaded edge comes through the colour cut as a neutral mid-dark grey (measured: 83-88)
            shade = colour.max() - colour.min() < 12 and 55 < colour.mean() < 135
            # Not compared with the part's main colour any more: beside a tiny part (sample_b's collar) the largest piece
            # was itself a sliver - the whole outline of the back - and everything "matched" it.
            if (size < 40 and size < sizes.max()) or (size / longest < SLIVER_WIDTH and shade):
                slivers |= labels == index
        if slivers.any():
            removed["sliver"] = round(float(slivers.sum()) / total, 3)
            gone |= slivers
    if not gone.any():
        return layer, removed
    pixels[gone, 3] = 0
    return Image.fromarray(pixels, "RGBA"), removed


_SKIN_LIKE = ("pink", "beige", "peach", "cream", "orange", "red", "brown", "tan", "skin", "nude", "salmon", "coral", "gold", "yellow", "lining")


def _no_skin_words(words: str) -> bool:
    """True when nothing in a part's words says it could be skin-coloured itself: then skin colour in its picture is bare body."""
    return not any(word in str(words).lower() for word in _SKIN_LIKE)


def odd_views(layers: dict[str, Image.Image], bases: dict[str, Image.Image]) -> dict[str, str]:
    """{view: Korean reason} for the views of one part that are not the same garment as the two others: the two
    others agree in how high and low they reach (within ODD_EXTENT of the figure's height) or in colour, and this
    one does not. Nothing is said when all three differ - then no view can be called the odd one."""
    stats = {}
    for view, layer in layers.items():
        bins = _row_bins(layer, bases[view])
        if bins is None:
            continue
        rows = np.nonzero(bins)[0]
        pixels = np.asarray(layer)
        stats[view] = (rows[0] / 200.0, rows[-1] / 200.0, pixels[pixels[..., 3] > 128][:, :3].astype(np.float32).mean(axis=0))
    out = {}
    if len(stats) < 3:
        return out
    for view in stats:
        a, b = (stats[other] for other in stats if other != view)
        mine = stats[view]
        if abs(a[0] - b[0]) <= ODD_EXTENT and abs(a[1] - b[1]) <= ODD_EXTENT:
            if abs(mine[0] - (a[0] + b[0]) / 2) > ODD_EXTENT + abs(a[0] - b[0]) / 2:
                out[view] = "다른 두 면과 위쪽 끝이 다릅니다"
            elif abs(mine[1] - (a[1] + b[1]) / 2) > ODD_EXTENT + abs(a[1] - b[1]) / 2:
                out[view] = "다른 두 면과 아래쪽 끝이 다릅니다"
        if view not in out and float(np.abs(a[2] - b[2]).sum()) <= 0.6 * ODD_COLOUR and min(float(np.abs(mine[2] - a[2]).sum()), float(np.abs(mine[2] - b[2]).sum())) > ODD_COLOUR:
            out[view] = "다른 두 면과 색이 다릅니다"
    return out


VIEW_TEXT = ("Image 1 shows a plain {body} mannequin {seen}. Dress it only in {part} of the character in image 2, drawn as it looks {seen}, fitted "
             "to the body. Image 3 shows how the whole outfit sits on this mannequin from the front, the side and behind: take only {part} from it. "
             "Nothing else: no {others}, no bra, no underwear, no hair, no skin colour; everywhere else the bare {body} mannequin shows. " + KEEP1)


def tidy(illustration, sheet_folder, *, redraw: bool = True, tries: int = 3, options: dict | None = None, log=print) -> dict:
    """Last pass over the part layers: clean_view on every view; then the views that are empty or lost more than
    LOST_LIMIT of their cloth (to these rules or to the leak pass) are drawn again, that view alone (VIEW_TEXT),
    and the cleanest try is kept if it is better. Returns {part id: {view: {"removed": {...}, "redrawn": seed | None}}}.
    Writes layer_<view>.png, the trimmed pictures, parts.json and the notes; the per-view picture is pasted into on_body*.png."""
    folder = Path(sheet_folder)
    plan_data = read_plan(folder)
    template, cells = template3(folder)
    key = folder_key(folder, Image.open(illustration))
    bases = {view: template.crop((x0, 0, x1, template.height)) for view, (x0, x1) in cells.items()}
    whole_raw = Image.open(folder / ("turnaround_key.png" if key else "turnaround.png")).convert("RGB")
    turn = cut_views(template, whole_raw, cells, key)
    wanted = built_parts(plan_data)
    by_id = {part["id"]: part for part in plan_data["parts"]}
    data = parts.load(folder)
    state = _state(folder)
    entries = {entry["id"]: entry for entry in data["parts"] if entry.get("on_body") and entry.get("use", True)}
    names = {"front": "정면", "left": "측면", "back": "후면"}
    reasons = {"bra": "옆모습 가슴에 그려진 속옷", "beyond": "정면보다 길게 그려진 부분", "sliver": "마네킹 윤곽선 찌꺼기",
               "band": "이 파츠가 있을 자리 밖의 덩어리", "invented": "다른 면에도 삼면도에도 없는 옷", "skin": "살색으로 칠해진 맨몸"}
    layers = {part: {view: Image.open(_layer_file(folder / "parts" / entry["folder"], view)).convert("RGBA") for view in VIEWS}
              for part, entry in entries.items()}
    kinds = {part: entry.get("kind", "") for part, entry in entries.items()}
    report: dict = {}
    whys: dict[str, dict[str, str]] = {}
    again = []
    for part, entry in entries.items():
        raw = cut_views(template, Image.open(folder / "parts" / entry["folder"] / ("on_body_key.png" if key else "on_body.png")).convert("RGB"), cells, key)
        why_again = {}
        for view in VIEWS:
            drawn = int((np.asarray(raw[view].getchannel("A")) > 128).sum())
            layers[part][view], removed = clean_view(view, layers[part][view], layers[part]["front"], turn[view], bases, entry.get("kind", ""), dict(layers[part]),
                                                          skin=_no_skin_words(entry.get("words", "")))
            left = int((np.asarray(layers[part][view].getchannel("A")) > 128).sum())
            body = int((np.asarray(bases[view].convert("L")) < 246).sum())
            report.setdefault(part, {})[view] = {"removed": removed, "redrawn": None, "kept": round(left / max(drawn, 1), 2)}
            if removed:
                log(f"파츠 {part} {names[view]}: " + ", ".join(f"{reasons[why]} {share:.0%}" for why, share in removed.items()) + " 잘라냄")
            moved = state["parts"].get(part, {}).get("check", {}).get("views", {}).get(view, {}).get("shift")
            if left < _least(kinds.get(part, "")) * body:
                why_again[view] = "비어 있습니다"
            elif left < (1.0 - LOST_LIMIT) * drawn:
                why_again[view] = f"그린 것의 {1 - left / max(drawn, 1):.0%} 를 잘라냈습니다"
            elif "bra" in removed or "band" in removed or "invented" in removed:
                why_again[view] = "없는 옷이 같이 그려졌습니다"
            elif moved is not None and moved > SHIFT_LIMIT:
                why_again[view] = f"마네킹이 {moved:.0f}px 어긋났습니다"
        for view, why in odd_views(layers[part], bases).items():
            why_again.setdefault(view, why)
        whys[part] = dict(why_again)
        again += [(part, view) for view in VIEWS if view in why_again]
    bad: dict[str, dict[str, str]] = {part: {} for part in entries}
    if redraw:
        reference = _reference(illustration)
        for part, view in again:
            if part not in by_id:
                continue
            x0, x1 = cells[view]
            others = [other for other in wanted if other["id"] != part]
            text = VIEW_TEXT.format(part="the " + drawn_words(by_id[part]), seen=VIEW_WORDS[view], others=", no ".join(dict.fromkeys(o.get("short") or o["words"] for o in others)) or "other clothes", **tone(key))
            log(f"파츠 {part} {entries[part].get('name_ko', '')} {names[view]}: {whys[part][view]} - 이 면만 다시 그립니다.")
            old_left = int((np.asarray(layers[part][view].getchannel("A")) > 128).sum())
            body = int((np.asarray(bases[view].convert("L")) < 246).sum())
            best = None
            for attempt in range(tries):
                seed = 201 + attempt
                raw = klein.edit(text, [shown(bases[view], key), reference, whole_raw], bases[view].size, seed, options=options)
                result = check(bases[view], seen(bases[view], raw, key), {view: (0, bases[view].width)}, None if key else GREY_LIMIT)
                cut = cut_views(bases[view], raw, {view: (0, bases[view].width)}, key)[view]
                drawn = int((np.asarray(cut.getchannel("A")) > 128).sum())
                trial = {other: dict(views) for other, views in layers.items()}
                trial[part][view] = cut
                for item in leaks(trial, kinds, _apart(by_id.values())).get(part, {}).get(view, []):
                    pixels = np.asarray(trial[part][view]).copy()
                    pixels[item["mask"], 3] = 0
                    trial[part][view] = Image.fromarray(pixels, "RGBA")
                front = trial[part]["front"]
                cleaned, removed = clean_view(view, trial[part][view], front, turn[view], bases, entries[part].get("kind", ""), dict(trial[part]),
                                              skin=_no_skin_words(entries[part].get("words", "")))
                left = int((np.asarray(cleaned.getchannel("A")) > 128).sum())
                kept = left / max(drawn, 1)
                trial[part][view] = cleaned
                odd = odd_views(trial[part], bases).get(view)
                fine = (result["ok"] and left >= _least(kinds.get(part, "")) * body and kept >= 1.0 - LOST_LIMIT and not odd
                        and not any(why in removed for why in ("bra", "band", "invented")))
                log(f"  seed {seed}: {shift_text(result)}, 그린 것 중 남은 것 {kept:.0%}{' - 통과' if fine else ''}")
                score = (fine, result["ok"] and left >= _least(kinds.get(part, "")) * body, kept)
                if best is None or score > best[0]:
                    best = (score, raw, cleaned, result, seed, kept, removed)
                if fine and kept >= 0.9:
                    break
            score, raw, cleaned, result, seed, kept, removed = best
            if not score[1] or (old_left >= _least(kinds.get(part, "")) * body and not score[0]):
                report[part][view]["failed"] = True
                bad[part][view] = whys[part][view]
                log(f"  {names[view]}은 그 면만 다시 그려도 나아지지 않았습니다. 그대로 두고 표시합니다.")
                continue
            layers[part][view] = cleaned
            report[part][view].update(redrawn=seed, removed=removed, kept=round(kept, 2))
            home = folder / "parts" / entries[part]["folder"]
            for name, picture in (("on_body_key.png", raw), ("on_body.png", seen(bases[view], raw, key))) if key else (("on_body.png", raw),):
                sheet = Image.open(home / name).convert("RGB")
                sheet.paste(picture, (x0, 0))
                sheet.save(home / name)
            record = state["parts"].setdefault(part, {})
            if record.get("check", {}).get("views", {}).get(view) is not None:
                record["check"]["views"][view] = result["views"][view]
            if record.get("check", {}).get("views"):
                shifts = [value.get("shift") or 0.0 for value in record["check"]["views"].values()]
                record["check"]["shift"] = max(shifts)
                record["check"]["off"] = [name for name, value in record["check"]["views"].items() if (value.get("shift") or 0.0) > SHIFT_LIMIT]
            record["notes"] = [note for note in record.get("notes", []) if not note.startswith(names[view] + "은 그 면만")]
            record["notes"].append(f"{names[view]}은 그 면만 따로 다시 그렸습니다 (seed {seed}): 다른 면과 세부가 다를 수 있습니다.")
            record.setdefault("view_seeds", {})[view] = seed
    for part, entry in entries.items():
        home = folder / "parts" / entry["folder"]
        views = _write_layers(home, layers[part])
        _carry_counts(entry, views)
        entry["views"] = views
        record = state["parts"].setdefault(part, {})
        record["notes"] = [note for note in record.get("notes", []) if not note.startswith(("정리: ", "그림에 파츠가 거의 없습니다", "믿을 수 없는 면", "마네킹이 "))]
        # What is still wrong after everything: a view that could not be redrawn, that is still off the template, or
        # that is still not the same garment as the other two. The 3D step leaves such a side view out (sheet_layers).
        if not redraw:
            bad[part].update(whys.get(part, {}))
        for view, value in record.get("check", {}).get("views", {}).items():
            if (value.get("shift") or 0.0) > SHIFT_LIMIT:
                bad[part].setdefault(view, f"마네킹이 {value['shift']:.0f}px 어긋났습니다")
        for view, why in odd_views(layers[part], bases).items():
            bad[part].setdefault(view, why)
        record["bad_views"] = bad[part]
        if bad[part]:
            record["notes"].append("믿을 수 없는 면: " + "; ".join(f"{names[view]} ({why})" for view, why in bad[part].items()))
        cut = {view: value["removed"] for view, value in report[part].items() if value["removed"]}
        if cut:
            record["notes"].append("정리: " + "; ".join(f"{names[view]} " + ", ".join(f"{reasons[why]} {share:.0%}" for why, share in removed.items()) for view, removed in cut.items()) + " 을 잘라냈습니다.")
        empty = [names[view] for view in VIEWS if PART_VIEW[view] not in views]
        if empty:
            record["notes"].append("그림에 파츠가 거의 없습니다: " + ", ".join(empty))
        record["tidy"] = report[part]
    _keep_state(folder, state)
    parts.save(folder, data)
    return report


def _carry_counts(entry: dict, views: dict) -> None:
    """New views of a part keep the counts (pairs) its old views had."""
    for name, view in views.items():
        view["count"] = entry.get("views", {}).get(name, {}).get("count", view["count"])


def _old_entries(folder: Path) -> list[dict]:
    path = folder / "parts" / "parts.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("parts", []) if path.is_file() else []
    except json.JSONDecodeError:
        return []


def stacked(sheet_folder) -> Image.Image:
    """All cut part layers put back on the bare mannequins, inner layers first: what the 3D outfit is built from.
    Beside the turnaround it shows at once what the parts lost or added."""
    folder = Path(sheet_folder)
    template, cells = template3(folder)
    sheet = template.convert("RGBA")
    data = parts.load(folder)
    for part in sorted((p for p in data["parts"] if p.get("on_body")), key=lambda p: p.get("layer", 4)):
        for view, (x0, _) in cells.items():
            path = folder / "parts" / part["folder"] / f"layer_{view}.png"
            if view == "left" and part.get("side") == "right" and _limb_of(part):
                continue                # the template's side view is the wearer's left: the right limb is hidden behind the left one
            if path.is_file():
                sheet.alpha_composite(Image.open(path).convert("RGBA"), (x0, 0))
    return sheet.convert("RGB")


def run(illustration, sheet_folder, settings: dict, *, profile=None, template_from=None, seed: int = 1, tries: int = TRIES, log=print) -> Path:
    """Illustration -> plan (kept if there is one), turnaround, part layers, breakdown sheet and overview."""
    folder = prepare(sheet_folder, profile, template_from, log=log)
    make_plan(illustration, folder, settings, log=log)
    turnaround(illustration, folder, seed=seed, tries=tries, log=log)
    part_layers(illustration, folder, seed=seed, tries=tries, log=log)
    settle_leaks(illustration, folder, log=log)
    tidy(illustration, folder, log=log)
    return finish(folder, log=log)


def finish(sheet_folder, log=print) -> Path:
    """The pictures made from the part layers: parts_stacked.png, breakdown.png (parts.compose) and the overview."""
    folder = Path(sheet_folder)
    stacked(folder).save(folder / "parts_stacked.png")
    try:
        parts.compose(folder, log=lambda text: None)
    except Exception as error:      # the breakdown sheet is a view of the result, not the result
        log(f"분해도(breakdown.png)를 만들지 못했습니다: {error}")
    return overview(folder, log=log)


# ---------------------------------------------------------------------------------------------------------
# 5. Layers from ready part pictures (a parts folder read from a breakdown sheet: parts.read_sheet)

VIEW_WORDS = {"front": "seen from the front", "left": "seen from the side", "back": "seen from behind"}
_SIDE_WORDS = {"front": "from the front", "left": "from the side", "back": "from behind"}
# What a part read from a sheet is called in the instruction: its name on the sheet may be in any language, so the
# word comes from the folder slug parts.classify_name gave it.
_SLUG_NOUNS = {"bolero": "cropped bolero jacket", "swimsuit": "one-piece swimsuit", "frill": "frilled garters", "socks": "long socks",
               "stockings": "stockings", "garter": "garter", "top": "top", "hair_ornament": "hair ornament", "hair_ribbon": "hair ribbon"}
_PAIR_WORDS = {"hands": " (one on each hand)", "feet": " (one on each foot)", "legs": " (one on each leg)"}
NOT_ON_BODY = ("hair", "headwear", "eyewear", "prop")       # kinds that are listed but not dressed or built for now


def _sheet_noun(part: dict) -> str:
    if part.get("words"):
        return part["words"]
    slug = str(part.get("folder", "")).split("_", 1)[-1]
    return _SLUG_NOUNS.get(slug, slug.replace("_", " ") or "garment")


def _part_picture(path: Path, longest: int = 768) -> Image.Image:
    """A part's cut-out as klein is shown it: on white, enlarged up to three times to about `longest` pixels."""
    picture = klein.flat(Image.open(path))
    scale = min(longest / max(picture.size), 3.0)
    size = (max(int(round(picture.width * scale / 16)), 1) * 16, max(int(round(picture.height * scale / 16)), 1) * 16)
    return picture.resize(size, Image.LANCZOS)


# A sheet's part dressed with the turnaround beside it (way "a3" of the illustration path, for ready part pictures):
# the part's own picture says what the garment looks like, the turnaround drawn from the sheet's character
# illustration says where it sits and how large it is. Without the turnaround a scarf hung to the hips, the frills
# sat at the knees and thigh-high socks came out knee-high: one picture of a garment alone carries no scale.
SHEET_TEXT = ("Image 1 shows a plain {body} mannequin {seen}. Image 2 shows one garment alone: the {noun}. Image 3 shows this same mannequin wearing a whole "
              "outfit that includes this {noun}. Dress the mannequin of image 1 only in the {noun}{pair}: it looks as in image 2, with the same colours and "
              "details, and it sits exactly where it sits in image 3, at the same size and length. Nothing else of image 3: no {others}, no bra, no underwear, "
              "no hair, no skin colour; everywhere else the bare {body} mannequin shows. " + KEEP1)
SHEET_GUESS_TEXT = ("Image 1 shows a plain {body} mannequin {seen}. The next pictures show one garment alone, the {noun}: {told}. The last picture, image {last}, "
                    "shows this same mannequin wearing a whole outfit that includes this {noun}. Dress the mannequin of image 1 only in the {noun}{pair}, drawn as "
                    "it looks {side}: the same colours and details as in the garment's pictures, and sitting exactly where it sits in image {last}, at the same "
                    "size and length. Nothing else of image {last}: no {others}, no bra, no underwear, no hair, no skin colour; everywhere else the bare {body} "
                    "mannequin shows. " + KEEP1)


def dress_from_pictures(sheet_folder, *, only=None, key: str = "auto", seed: int = 1, tries: int = TRIES, options: dict | None = None,
                        placed: bool = False, log=print) -> Path:
    """A parts folder with ready pictures (parts\\parts.json + NN_slug\\front.png ...) -> the same registered layers
    as part_layers makes: parts\\NN_slug\\on_body.png and layer_<view>.png. The given pictures are not touched.

    Each view of the template is dressed on its own (the spike's E4b: one part picture + one mannequin stays in
    place and shows that very part): from the part's own picture of that view when there is one; else from the
    pictures there are, with the instruction to draw the side that is missing - those views are marked guessed
    ("layers"[view]["guessed"] in parts.json), as are views whose own picture the sheet marked guessed."""
    folder = Path(sheet_folder)
    data = parts.load(folder)
    template, cells = template3(folder)
    pictures = [Image.open(folder / "parts" / part["folder"] / view["file"]) for part in data["parts"] if part.get("kind") not in NOT_ON_BODY
                for view in part.get("views", {}).values() if (folder / "parts" / part["folder"] / view["file"]).is_file()]
    key = folder_key(folder, pictures, key)
    log(f"마네킹 색: {key or 'grey'}")
    state = _state(folder)
    # `placed`: the turnaround of the whole outfit (sheet_turnaround) is shown as one more reference, and the other
    # parts are named as unwanted. The words then come from the sheet's plan (plan_from_sheet), which may be corrected.
    whole = None
    plan_parts = {item["id"]: item for item in read_plan(folder)["parts"]} if (folder / PLAN_FILE).is_file() else {}
    if placed:
        path = folder / ("turnaround_key.png" if key else "turnaround.png")
        if not path.is_file():
            raise RuntimeError(f"{path} 가 없습니다. 먼저 삼면도를 그리세요 (parts_gen.sheet_turnaround).")
        whole = Image.open(path).convert("RGB")
    worn = [item for item in data["parts"] if item.get("use", True) and item.get("kind") not in NOT_ON_BODY and item.get("place") not in ("head", "face", "held")]

    def called(item: dict, short: bool = False) -> str:
        planned = plan_parts.get(item["id"], {})
        return str(planned.get("short") or _sheet_noun(item)) if short else str(planned.get("words") or _sheet_noun(item))

    for part in data["parts"]:
        if not part.get("use", True) or part.get("kind") in NOT_ON_BODY or part.get("place") in ("head", "face", "held"):
            continue
        if only is not None and part["id"] not in only:
            continue
        home = folder / "parts" / part["folder"]
        # ("generated": a view this function drew itself in an earlier run - not a picture of the sheet to dress from.)
        have = {view: home / part["views"][PART_VIEW[view]]["file"] for view in VIEWS
                if PART_VIEW[view] in part["views"] and not part["views"][PART_VIEW[view]].get("generated")}
        have = {view: path for view, path in have.items() if path.is_file()}
        if not have:
            continue
        noun = called(part)
        others = ", no ".join(dict.fromkeys(called(other, short=True) for other in worn if other["id"] != part["id"])) or "other clothes"
        place = part.get("place", "unknown")
        if place == "unknown" and part.get("refs"):          # a frill fastened to the socks sits where the socks sit
            other = next((item for item in data["parts"] if item["id"] == part["refs"][0]), None)
            place = (other or {}).get("place", "unknown")
        count = max((view.get("count", 1) for view in part["views"].values()), default=1)
        pair = _PAIR_WORDS.get(place, "") if count >= 2 or part.get("kind") in ("legwear", "footwear", "gloves") else ""
        log(f"파츠 {part['id']} {part.get('name_ko', '')} ({noun})")
        words = tone(key)
        sheet = shown(template, key).copy()
        records, layer_info = {}, {}
        for view, (x0, x1) in cells.items():
            base = template.crop((x0, 0, x1, template.height))
            there = whole.crop((x0, 0, x1, whole.height)) if whole is not None else None
            if view in have:
                references = [shown(base, key), _part_picture(have[view])]
                instruction = (f"Put the {noun} of image 2 on the {words['body']} mannequin of image 1, {VIEW_WORDS[view]}, fitted to its body{pair}. "
                               f"The mannequin wears nothing else. {KEEP1.format(**words)}")
                if there is not None:
                    references.append(there)
                    instruction = SHEET_TEXT.format(noun=noun, seen=VIEW_WORDS[view], pair=pair, others=others, **words)
                guessed = bool(part["views"][PART_VIEW[view]].get("guessed", False))
            else:
                given = [other for other in VIEWS if other in have]
                references = [shown(base, key)] + [_part_picture(have[other]) for other in given]
                told = " and ".join(f"image {index} shows it {_SIDE_WORDS[other]}" for index, other in enumerate(given, 2))
                instruction = (f"The pictures show one {noun}: {told}. Put this same {noun} on the {words['body']} mannequin of image 1, which is "
                               f"{VIEW_WORDS[view]}: draw it as it looks {_SIDE_WORDS[view]}, with the same colours and details, fitted to its body{pair}. "
                               f"The mannequin wears nothing else. {KEEP1.format(**words)}")
                if there is not None:
                    references.append(there)
                    instruction = SHEET_GUESS_TEXT.format(noun=noun, seen=VIEW_WORDS[view], told=told, last=len(references), side=_SIDE_WORDS[view], pair=pair,
                                                          others=others, **words)
                guessed = True
            picture, record = draw_checked(instruction, references, base, {view: (0, base.width)}, key=key, seed=seed, tries=tries, options=options, log=log,
                                           what=f"파츠 {part['id']} {view}{' (추정)' if guessed and view not in have else ''}")
            sheet.paste(picture, (x0, 0))
            records[view] = record
            layer_info[view] = {"file": f"layer_{view}.png", "guessed": guessed, "from": "own picture" if view in have else "guessed from " + ", ".join(given),
                                "shift": record["check"]["shift"], "grey": record["check"]["grey"], "seed": record["seed"]}
        seen(template, sheet, key).save(home / "on_body.png")
        if key:
            sheet.save(home / "on_body_key.png")
        for view, layer in cut_views(template, sheet, cells, key).items():
            layer.save(home / f"layer_{view}.png")
            (home / f"full_{view}.png").unlink(missing_ok=True)        # what fit_parts kept of an older picture
            if view not in have:
                # The side the sheet did not show, as klein guessed it: onto the breakdown sheet too, marked guessed.
                trimmed = _trim(layer)
                name = f"{PART_VIEW[view]}_guessed.png"
                if trimmed is not None:
                    trimmed[0].save(home / name)
                    part["views"][PART_VIEW[view]] = {"file": name, "guessed": True, "generated": True, "count": 1, "caption": "", "size": list(trimmed[0].size)}
                else:
                    part["views"].pop(PART_VIEW[view], None)
        part["on_body"] = "on_body.png"
        part["layers"] = layer_info
        part["placed"] = bool(whole is not None)
        merged = {"views": {view: record["check"]["views"][view] for view, record in records.items()}}
        merged["shift"] = max((value["shift"] or 0.0) for value in merged["views"].values())
        merged["grey"] = max(value["grey"] for value in merged["views"].values())
        merged["ok"] = all(record["check"]["ok"] for record in records.values())
        notes = [f"{ {'front': '정면', 'left': '측면', 'back': '후면'}[view] }은 추정해서 그린 것입니다." for view in VIEWS if view not in have]
        state["parts"][part["id"]] = {"check": merged, "seed": "/".join(str(records[view]["seed"]) for view in VIEWS),
                                      "tries": sum(records[view]["tries"] for view in VIEWS), "seconds": round(sum(records[view]["seconds"] for view in VIEWS), 1),
                                      "instruction": {view: records[view]["instruction"] for view in VIEWS}, "notes": notes}
        _keep_state(folder, state)
        parts.save(folder, data)
    return folder / "parts" / "parts.json"


def tidy_sheet(sheet_folder, log=print) -> dict:
    """clean_view (the bra on the side view, slivers of the body's edge, a side or back longer than the front) over
    the layers dress_from_pictures made. Nothing is drawn again here. Returns {part id: {view: removed}}."""
    folder = Path(sheet_folder)
    template, cells = template3(folder)
    bases = {view: template.crop((x0, 0, x1, template.height)) for view, (x0, x1) in cells.items()}
    report = {}
    state = _state(folder)
    names = {"front": "정면", "left": "측면", "back": "후면"}
    plan_parts = {item["id"]: item for item in read_plan(folder)["parts"]} if (folder / PLAN_FILE).is_file() else {}
    for part in parts.load(folder)["parts"]:
        home = folder / "parts" / part["folder"]
        if not part.get("on_body") or not all((home / f"layer_{view}.png").is_file() for view in VIEWS):
            continue
        layers = {view: Image.open(_layer_file(home, view)).convert("RGBA") for view in VIEWS}
        # (skin: only for a part dressed beside the turnaround, whose bare thighs klein copies now and then - and
        #  only when the plan's words say the part itself has no such colour)
        skin = bool(part.get("placed")) and part["id"] in plan_parts and _no_skin_words(plan_parts[part["id"]].get("words", ""))
        for view in VIEWS:
            layers[view], removed = clean_view(view, layers[view], layers["front"], None, bases, part.get("kind", ""), skin=skin)
            if removed:
                layers[view].save(_layer_file(home, view))
                report.setdefault(part["id"], {})[view] = removed
                log(f"파츠 {part['id']} {view}: 정리 {removed}")
        record = state["parts"].setdefault(part["id"], {})
        bad = {view: f"마네킹이 {value['shift']:.0f}px 어긋났습니다" for view, value in record.get("check", {}).get("views", {}).items()
               if (value.get("shift") or 0.0) > SHIFT_LIMIT}
        for view, why in odd_views(layers, bases).items():
            bad.setdefault(view, why)
        record["bad_views"] = bad
        record["notes"] = [note for note in record.get("notes", []) if not note.startswith("믿을 수 없는 면")]
        if bad:
            record["notes"].append("믿을 수 없는 면: " + "; ".join(f"{names[view]} ({why})" for view, why in bad.items()))
            log(f"파츠 {part['id']}: " + record["notes"][-1])
    _keep_state(folder, state)
    return report


# ---------------------------------------------------------------------------------------------------------
# 6. From the part layers to the sheet folder "kk2vrc_sheet.py build" reads (sheet.py), and the whole way

# How sheet.py is told to treat a part, by its kind:
#   rank   inside (1) to outside; the plan's own "layer" number wins when the part has one.
#   loose  "skirt": cloth right across the legs below the hips is lofted as a skirt with sway bones;
#          "none": never (a leotard, stockings or a jacket must not become a tube around the hips).
#   hang   whether paint beside the body's outline becomes flat pieces (scarf ends, a collar, frills, wide cuffs).
#          Off for cloth that only ever lies on the skin: there such paint is a leftover of the cut.
LAYER_RULES = {"bodysuit": (1, "none", False), "legwear": (2, "none", False), "bottom": (3, "none", False), "footwear": (3, "none", True),
               "dress": (3, "skirt", True), "skirt": (3, "skirt", True), "top": (4, "none", True), "gloves": (3, "none", False),     # gloves under a jacket's cuffs
              
               "frill": (6, "none", True), "neckwear": (6, "none", True), "accessory": (6, "none", True), "other": (6, "auto", True)}
LOW_KINDS = ("skirt", "bottom", "legwear", "footwear", "accessory", "frill")     # worn at the hips or below: nothing wide of theirs is on the chest
TUBE_KINDS = ("gloves", "legwear")      # cloth around a limb: front and back show the same outline
TUBE_SHARE = 0.6        # a front (or back) with less than this share of the other's cloth has lost some: filled from the other
SHEER_WORDS = ("see-through", "sheer", "transparent", "シースルー", "透け", "시스루")
SHEER_ALPHA = 150       # of 255. Above sheet.PAINTED (0.5), or the 3D step would take the cloth for a hole
LINE_WIDTH = 6.0        # a detached piece nowhere thicker than this many pixels: a leftover line of the body's edge, not cloth
# Kinds whose SIDE picture the 3D step is given. sheet.py uses a side picture on trunk and legs only (never on the
# arms), and the stage-2 builds showed what it brings for small parts and limbs: green streaks beside the breast
# from a neckerchief's side view, dashed lines down a stocking, 200 of 3452 triangles of the legwear. Front and
# back alone make a cleaner tube. A side view marked unreliable by tidy (bad_views) is left out for every kind.
# And on the trunk the lowered arm hides half the garment in the side view: a leotard's side picture is its front
# half, and the 3D step read the rest as "no cloth here" (the ragged holes under the arm). So only a skirt or dress
# keeps its side picture - its loft reads how far the skirt stands out front and back from it - with the gaps the
# hand left in it filled row by row (_rows_filled).
SIDE_KINDS = ("dress", "skirt", "footwear")     # footwear: sheet.py builds sole and heel from the side picture
LOOSE_SHARE = 0.015     # of a main garment's cloth: a detached piece smaller than this is a scrap of the cut (pink hem scraps floating at the thighs)
SHEET_SCALE = 2         # the layers are written this much larger than klein drew them (smoother cut edges, same detail)


def _pieces_dropped(alpha: np.ndarray, share: float = 0.004) -> np.ndarray:
    """The painted mask without detached specks and hairlines (what the cut leaves of outlines and of parts that
    were cut away). A piece joined to the garment is never touched."""
    from scipy import ndimage

    cloth = alpha > 128
    labels, count = ndimage.label(cloth)
    if count < 2:
        return cloth
    sizes = ndimage.sum(cloth, labels, range(1, count + 1))
    least = max(40.0, share * float(sizes.sum()))
    # How thick each piece is at its thickest: a curved hairline has a large box and a fair area, but nowhere
    # more than a few pixels across.
    thick = 2.0 * ndimage.maximum(ndimage.distance_transform_edt(cloth), labels, range(1, count + 1))
    keep = np.zeros(count + 1, dtype=bool)
    keep[1:] = (sizes == sizes.max()) | ((sizes >= least) & (thick >= LINE_WIDTH))
    return keep[labels]


def _rows_filled(picture: Image.Image) -> Image.Image:
    """A side picture with the gaps between cloth and cloth in each row filled with the nearest colour: what the
    hanging arm and hand hid. Only gaps with the garment's cloth on both sides in the row and above and below."""
    from scipy import ndimage

    pixels = np.asarray(picture).copy()
    cloth = pixels[..., 3] > 128
    if cloth.sum() < 200:
        return picture
    left = np.maximum.accumulate(cloth, axis=1)
    right = np.maximum.accumulate(cloth[:, ::-1], axis=1)[:, ::-1]
    above = np.maximum.accumulate(cloth, axis=0)
    below = np.maximum.accumulate(cloth[::-1], axis=0)[::-1]
    gap = ~cloth & left & right & above & below
    if gap.any():
        _, nearest = ndimage.distance_transform_edt(~cloth, return_indices=True)
        pixels[gap, :3] = pixels[nearest[0][gap], nearest[1][gap], :3]
        pixels[gap, 3] = 255
    return Image.fromarray(pixels, "RGBA")


def _sheer_mask(home: Path, view: str, cells: dict, key: str | None) -> np.ndarray | None:
    """Where the part's picture shows the mannequin's key colour THROUGH the cloth (tinted, darker): see-through."""
    path = home / "on_body_key.png"
    if not key or not path.is_file():
        return None
    x0, x1 = cells[view]
    raw = Image.open(path).convert("RGB")
    pixels = np.asarray(raw.crop((x0, 0, x1, raw.height))).astype(np.float32) / 255.0
    hue, saturation, _ = klein._hue_saturation(pixels)
    near = np.abs((hue - klein._key_hue(key) + 180.0) % 360.0 - 180.0) <= 40.0
    return near & (saturation >= 0.18)


def layer_pictures(sheet_folder, part: dict, cells: dict | None = None, key: str | None = None) -> tuple[dict[str, Image.Image], list[str]]:
    """One part's registered layers as the 3D step gets them: {view: RGBA} and what was changed (Korean notes).

    Rules only, nothing is drawn: detached specks and hairlines go; for cloth around a limb (TUBE_KINDS) a front
    or back view that shows much less than the other is filled from the other, mirrored (the same outline seen
    from the other side - klein draws thin see-through cloth on one view and not on the other, and the cut loses
    it); see-through cloth (the part's words say so) is made half transparent where the mannequin shone through."""
    folder = Path(sheet_folder)
    home = folder / "parts" / part["folder"]
    layers, notes = {}, []
    for view in VIEWS:
        path = home / f"layer_{view}.png"
        if path.is_file():
            layers[view] = np.asarray(Image.open(path).convert("RGBA")).copy()
    names = {"front": "정면", "left": "측면", "back": "후면"}
    for view, pixels in layers.items():
        keep = _pieces_dropped(pixels[..., 3], LOOSE_SHARE if part.get("kind") in MAJOR_KINDS else 0.004)
        lost = int((pixels[..., 3] > 128).sum() - keep.sum())
        if lost:
            pixels[~keep, 3] = 0
            notes.append(f"{names[view]}: 떨어져 있는 점·가는 선 {lost}px 을 뺐습니다.")
    if part.get("kind") in LOW_KINDS and "left" in layers:
        # A wide piece of cloth on the side view's breast in a part that is worn at the hips or below: klein's bra.
        # (clean_view only knows it when the front view's chest is empty; a skirt's suspenders cross the chest there.
        # Straps are thin and survive: only what is still there after 4 pixels are worn off all round is taken.)
        from scipy import ndimage

        base = template3(folder)[0].crop((cells["left"][0], 0, cells["left"][1], HEIGHT)) if cells else klein.body_template(folder, "left", HEIGHT)
        mask, top, bottom, _ = _figure(base)
        cloth = layers["left"][..., 3] > 128
        breast = np.zeros_like(cloth)
        for y in range(top + int(0.17 * (bottom - top)), top + int(0.31 * (bottom - top))):
            columns = np.nonzero(mask[y])[0]
            if len(columns):
                breast[y, max(int(columns[0]) - 14, 0):int(columns[0] + 0.5 * (columns[-1] - columns[0]))] = True
        blob = ndimage.binary_opening(cloth & breast, iterations=4)
        if blob.sum() >= 150:
            gone = ndimage.binary_dilation(blob, iterations=7) & cloth & breast
            layers["left"][gone, 3] = 0
            notes.append(f"측면: 가슴에 그려진 속옷 같은 덩어리 {int(gone.sum())}px 을 뺐습니다 (이 파츠는 허리 아래 것).")
    if part.get("kind") in TUBE_KINDS and "front" in layers and "back" in layers and layers["front"].shape == layers["back"].shape:
        area = {view: int((layers[view][..., 3] > 128).sum()) for view in ("front", "back")}
        small, large = sorted(area, key=area.get)
        if area[large] >= 200 and area[small] < TUBE_SHARE * area[large]:
            other = layers[large][:, ::-1]
            fill = (other[..., 3] > 128) & ~(layers[small][..., 3] > 128)
            layers[small][fill] = other[fill]
            notes.append(f"{names[small]}에 천이 {names[large]}의 {area[small] / area[large]:.0%} 뿐이라, {names[large]} 그림을 뒤집어 빈 곳을 채웠습니다.")
    words = " ".join(str(part.get(name, "")) for name in ("words", "name", "name_ko")).lower()
    sheer = any(word in words for word in SHEER_WORDS)
    if sheer:
        if cells is None:
            _, cells = template3(folder)
        for view, pixels in layers.items():
            through = _sheer_mask(home, view, cells, key)
            cloth = pixels[..., 3] > 128
            # Without a key picture the dark cloth is taken as the sheer part.
            dark = pixels[..., :3].astype(np.float32).mean(axis=2) < 150
            mask = cloth & (through if through is not None else dark)
            pixels[mask, 3] = SHEER_ALPHA
        notes.append("비치는 천: 마네킹이 비쳐 보인 곳을 반투명으로 했습니다 (blend alpha).")
    return {view: Image.fromarray(pixels, "RGBA") for view, pixels in layers.items()}, notes


def _layer_order(entries: list[dict]) -> list[dict]:
    """Inside to outside: by the plan's "layer" number (or the kind's rank), then as listed."""
    def rank(entry: dict) -> tuple:
        return (int(entry.get("layer") or LAYER_RULES.get(entry.get("kind"), LAYER_RULES["other"])[0]), entry["id"])
    return sorted(entries, key=rank)


def sheet_layers(sheet_folder, *, name: str | None = None, profile: str | None = None, log=print) -> Path:
    """parts\\NN_slug\\layer_<view>.png -> <sheet folder>\\NN_slug\\front|back|left|right.png and sheet.json "layers":
    every built part its own layer, so its own mesh and its own switch in the package. Returns sheet.json.

    Order and distance from the skin: sheet.py stacks the layers 1.5 mm apart in the order listed. Eight parts
    listed one after the other would put the boots 12 mm off the foot although nothing is under them, so each
    layer gets "extra_mm" that takes it back to one step above the parts it really lies over (those whose paint
    overlaps its own in some view)."""
    from scipy import ndimage

    from . import sheet

    folder = Path(sheet_folder)
    data = parts.load(folder)
    template, cells = template3(folder)
    key = _state(folder).get("key")
    key = None if key in (None, "grey") else key
    entries = _layer_order([part for part in data["parts"] if part.get("use", True) and part.get("on_body")
                            and (folder / "parts" / part["folder"] / "layer_front.png").is_file()])
    if not entries:
        raise RuntimeError(f"{folder / 'parts'} 에 마네킹에 입힌 파츠 그림(layer_front.png)이 없습니다. 먼저 파츠를 그리세요 (parts_gen.from_illustration / from_sheet).")
    info_path = folder / "sheet.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
    info["name"] = name or info.get("name") or folder.name
    if profile or "profile" not in info:
        from .pipeline import load_settings
        info["profile"] = profile or load_settings()["default_profile"]
    info.setdefault("arms_down", sheet.ARMS_DOWN)
    listed, masks, levels = [], [], []
    records = _state(folder).get("parts", {})
    view_names = {"front": "정면", "left": "측면", "back": "후면"}
    for index, part in enumerate(entries):
        pictures, notes = layer_pictures(folder, part, cells, key)
        bad = records.get(part["id"], {}).get("bad_views", {})
        if "left" in pictures and (part.get("kind") not in SIDE_KINDS or "left" in bad):
            del pictures["left"]
            notes.append("측면 그림은 3D에 쓰지 않았습니다 (" + (bad.get("left") or "팔다리·작은 파츠는 정면과 후면만으로 만듭니다") + ").")
        if "left" in pictures and part.get("kind") != "footwear":      # a shoe's side keeps the gap under the arch
            pictures["left"] = _rows_filled(pictures["left"])
        for view in ("front", "back"):
            other = "back" if view == "front" else "front"
            if view in bad and other in pictures and other not in bad and part.get("kind") in TUBE_KINDS + ("footwear",):
                pictures[view] = pictures[other].transpose(Image.FLIP_LEFT_RIGHT)
                notes.append(f"{view_names[view]} 그림을 믿을 수 없어 ({bad[view]}) {view_names[other]} 그림을 뒤집어 썼습니다.")
            elif view in bad:
                notes.append(f"주의: {view_names[view]} 그림을 믿을 수 없습니다 ({bad[view]}). 그대로 썼습니다.")
        home = folder / part["folder"]
        home.mkdir(parents=True, exist_ok=True)
        for old in home.glob("*.png"):
            old.unlink()
        mask = {}
        for view, picture in pictures.items():
            alpha = np.asarray(picture.getchannel("A"))
            if not (alpha > 128).any() and view != "front":
                continue                                    # an empty side or back says "no cloth here" to the 3D step: leave it out
            mask[view] = ndimage.binary_dilation(alpha > 128, iterations=3)
            large = picture.resize((picture.width * SHEET_SCALE, picture.height * SHEET_SCALE), Image.LANCZOS)
            large.save(home / f"{view}.png")
            if view == "left":      # the other side: the same picture mirrored (parts.py: "side" has no left or right)
                large.transpose(Image.FLIP_LEFT_RIGHT).save(home / "right.png")
        under = [levels[other] for other in range(index)
                 if any(view in masks[other] and (mask[view] & masks[other][view]).sum() >= 60 for view in mask)]
        level = max(under) + 1 if under else 0
        masks.append(mask)
        levels.append(level)
        rank, loose, hang = LAYER_RULES.get(part.get("kind"), LAYER_RULES["other"])
        if part.get("kind") == "top" and not any(word in str(part.get("words", "")).lower() for word in ("cape", "cloak", "coat", "poncho", "shawl")):
            # A sleeve drawn a little wider than the arm became flat cards hanging under the arms. Only a cape hangs.
            hang = False
        sheer = any("blend alpha" in note for note in notes)
        entry = {"folder": part["folder"], "label": part.get("name_ko") or part.get("name") or part["folder"], "blend": "alpha" if sheer else "cutout",
                 "loose": loose, "hang": hang, "extra_mm": round((level - index) * sheet.LAYER_GAP * 1000.0, 2), "part": part["id"], "kind": part.get("kind", "other")}
        if part.get("side") in ("left", "right"):
            entry["side"] = part["side"]        # the wearer's; its front and back pictures show only that side
        if part.get("kind") == "neckwear":
            entry["hang_from"] = "chest"        # a scarf's long ends hang from the chest, not from the arm they were drawn beside
        if notes:
            entry["notes"] = notes
        listed.append(entry)
        log(f"레이어 {part['folder']}: {part.get('kind')} · 피부에서 {level + 1}단 · {'치마' if loose == 'skirt' else '몸에 붙는 천'}"
            f"{' + 늘어진 조각' if hang else ''}{' · 반투명' if sheer else ''}" + "".join(f"\n    {note}" for note in notes))
    info["layers"] = listed
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info_path


def build_package(sheet_folder, out_dir, *, previews: bool = True, log=print) -> dict:
    """The sheet folder's layers -> .unitypackage, report and previews (sheet.convert: starts a batch-mode Unity)."""
    from . import sheet

    return sheet.convert(Path(sheet_folder), Path(out_dir), previews=previews, log=log)


def _drawn_with(part: dict) -> dict:
    return {"words": str(part.get("words", "")), "kind": str(part.get("kind", ""))}


def _changed_parts(folder: Path, plan_parts: list[dict], have: set) -> list[str]:
    """Ids of parts that have pictures drawn with other words or another kind than the plan says now: they must be
    drawn again. "side", "length" and "colour" are not looked at - those are applied to the kept drawing by
    fit_parts on every run, nothing is drawn for them. A part with pictures but no record (an older folder) gets
    the plan's words as its record."""
    state = _state(folder)
    changed = []
    for part in plan_parts:
        if part["id"] not in have:
            continue
        record = state["parts"].setdefault(part["id"], {})
        if "drawn_with" not in record:
            record["drawn_with"] = _drawn_with(part)
        elif record["drawn_with"] != _drawn_with(part):
            changed.append(part["id"])
    _keep_state(folder, state)
    return changed


def _mark_drawn(folder: Path, plan_parts: list[dict], drawn) -> None:
    state = _state(folder)
    for part in plan_parts:
        if part["id"] in drawn:
            state["parts"].setdefault(part["id"], {})["drawn_with"] = _drawn_with(part)
    _keep_state(folder, state)


def _done(folder: Path, step: str) -> bool:
    return bool(_state(folder).get("done", {}).get(step))


def _mark(folder: Path, step: str) -> None:
    state = _state(folder)
    state.setdefault("done", {})[step] = time.strftime("%Y-%m-%d %H:%M:%S")
    _keep_state(folder, state)


def from_illustration(illustration, sheet_folder, settings: dict, *, out=None, name: str | None = None, profile=None, template_from=None,
                      redo=(), seed: int = 1, tries: int = TRIES, previews: bool = True, plan_only: bool = False, log=print) -> dict:
    """THE WHOLE WAY from one character illustration: list of parts -> turnaround -> every part on the mannequin ->
    leak pass and tidy -> breakdown.png, parts_overview.jpg -> sheet layers -> (`out` given) the .unitypackage.

    Resumable: a step whose result is in the folder is not done again. `redo`: names of steps to do again
    anyway - "plan", "turnaround", "parts", "settle", "tidy", "all", or part ids ("03") whose pictures are to
    be drawn again. Doing a step again also does the later picture steps again.
    `plan_only`: stop after a NEW list of parts was written (plan_check.jpg shows it beside the illustration), so
    that its words can be corrected first - what the words do not say, no later step can bring back: with the
    tagger's words the three test outfits came out as look-alikes, with the words corrected by a person the
    turnaround had the white cuffs, the neck ribbon and the long scarf in 6 of 6 pictures.
    Returns {"folder", "plan", "turnaround", "breakdown", "overview", "sheet", "package" (None without `out`), "report"}."""
    redo = set(redo)
    folder = prepare(sheet_folder, profile, template_from, log=log)
    everything = "all" in redo
    if (everything or "plan" in redo) and (folder / PLAN_FILE).is_file():
        (folder / PLAN_FILE).replace(folder / (PLAN_FILE + ".old"))
    fresh = not (folder / PLAN_FILE).is_file()
    make_plan(illustration, folder, settings, log=log)
    plan_picture(folder, illustration, log=log)
    if fresh and plan_only:
        log(f"파츠 목록만 만들었습니다. {folder / 'plan_check.jpg'} 를 그림과 견주어 보고 {folder / PLAN_FILE} 의 words 를 고친 뒤 다시 실행하세요.")
        return {"folder": folder, "plan": folder / PLAN_FILE, "plan_check": folder / "plan_check.jpg", "turnaround": None, "breakdown": None,
                "overview": None, "sheet": None, "package": None, "report": None}
    again = everything or "plan" in redo or "turnaround" in redo or not (folder / "turnaround.png").is_file()
    if again:
        log("삼면도를 그립니다.")
        turnaround(illustration, folder, seed=seed, tries=tries, settings=settings, log=log)
    built = built_parts(read_plan(folder))
    wanted = [part["id"] for part in built]
    have = {entry["id"] for entry in _old_entries(folder) if entry.get("on_body") and (folder / "parts" / entry["folder"] / "layer_front.png").is_file()}
    changed = _changed_parts(folder, built, have)
    if changed and not (again or "parts" in redo):
        log(f"words 나 kind 가 바뀐 파츠는 다시 그립니다: {', '.join(changed)} (side · length · colour 만 바꾼 파츠는 그리지 않고 다시 맞춥니다)")
    todo = wanted if again or "parts" in redo else [part for part in wanted if part not in have or part in redo or part in changed]
    if todo:
        log(f"파츠를 그립니다: {', '.join(todo)}")
        part_layers(illustration, folder, only=todo, seed=seed, tries=tries, log=log)
        _mark_drawn(folder, built, todo)
    if todo or "settle" in redo or not _done(folder, "settle"):
        settle_leaks(illustration, folder, log=log)
        _mark(folder, "settle")
        again = True
    if todo or again or "tidy" in redo or not _done(folder, "tidy"):
        tidy(illustration, folder, log=log)
        _mark(folder, "tidy")
    # side, length, colour of the plan: rules only and from the layers as drawn, so done every time (the plan may have changed)
    fit_parts(folder, illustration, settings, log=log)
    sides = turnaround_sides(folder, log=log)
    result = _finish_and_build(folder, out, name, previews, log)
    result.update(plan=folder / PLAN_FILE, turnaround=folder / "turnaround.png", turnaround_sides=sides)
    return result


def from_sheet(picture, sheet_folder, settings: dict | None = None, *, out=None, name: str | None = None, profile=None, template_from=None,
               parts_from=None, redo=(), seed: int = 1, tries: int = TRIES, previews: bool = True, place: bool = True, log=print) -> dict:
    """THE WHOLE WAY from a ready-made outfit breakdown sheet picture: parts.read_sheet -> every part on the
    mannequin, each view from its own picture (missing views guessed and marked) -> tidy -> breakdown.png,
    overview -> sheet layers -> (`out` given) the .unitypackage.

    When the sheet shows the character as well (parts\\reference.png) and `place` is on: first a list of parts is
    written from the sheet (plan_from_sheet: parts_plan.json, may be corrected - words, side, length, colour), the
    whole outfit is drawn on the mannequins from that illustration (turnaround), and every part is dressed with
    the turnaround beside its own picture: the picture says what the garment is, the turnaround where it sits and
    how large it is (SHEET_TEXT). Then the cloth two parts share is cut from the one it does not belong to
    (settle_sheet). Without an illustration on the sheet (or `place` False): each part from its own picture alone.

    `parts_from`: a parts folder already read (and perhaps corrected by hand) to use instead of reading `picture`.
    Resumable like from_illustration; `redo`: "read", "turnaround", "parts", "all" or part ids."""
    import shutil

    redo = set(redo)
    folder = prepare(sheet_folder, profile, template_from, log=log)
    everything = "all" in redo
    if parts_from is not None and not (folder / "parts" / "parts.json").is_file():
        shutil.copytree(Path(parts_from), folder / "parts")
    elif everything or "read" in redo or not (folder / "parts" / "parts.json").is_file():
        if picture is None:
            raise RuntimeError("분해도 그림이 없습니다. 그림 파일을 주거나, 이미 읽은 parts 폴더를 주세요 (parts_from).")
        parts.read_sheet(picture, folder, log=log)
        everything = True
    data = parts.load(folder)
    reference = folder / "parts" / "reference.png"
    placed = bool(place) and reference.is_file()
    if placed:
        plan_from_sheet(folder, log=log)
        if everything or "turnaround" in redo or not (folder / "turnaround.png").is_file():
            log("삼면도를 그립니다 (분해도의 캐릭터 그림에서: 파츠의 자리와 크기를 정하는 데 씁니다).")
            turnaround(reference, folder, seed=seed, tries=tries, settings=settings, log=log)
            everything = True
    wearable = [part["id"] for part in data["parts"] if part.get("use", True) and part.get("kind") not in NOT_ON_BODY
                and part.get("place") not in ("head", "face", "held")]
    built, changed = [], []
    if placed:      # the plan written from the sheet may switch a part off ("use": false / "build": false)
        built = built_parts(read_plan(folder))
        planned = {part["id"] for part in built}
        wearable = [part for part in wearable if part in planned]
        have = {part["id"] for part in data["parts"] if part.get("on_body") and (folder / "parts" / part["folder"] / "layer_front.png").is_file()}
        changed = _changed_parts(folder, built, have)
        if changed and not (everything or "parts" in redo):
            log(f"words 나 kind 가 바뀐 파츠는 다시 그립니다: {', '.join(changed)} (side · length · colour 만 바꾼 파츠는 그리지 않고 다시 맞춥니다)")
    todo = [part["id"] for part in data["parts"] if part["id"] in wearable
            and (everything or "parts" in redo or part["id"] in redo or part["id"] in changed or not part.get("on_body")
                 or not (folder / "parts" / part["folder"] / "layer_front.png").is_file())]
    if todo:
        log(f"파츠를 마네킹에 입힙니다: {', '.join(todo)}")
        dress_from_pictures(folder, only=todo, seed=seed, tries=tries, placed=placed, log=log)
        _mark_drawn(folder, built, todo)
        if placed:
            settle_sheet(folder, log=log)
        tidy_sheet(folder, log=log)
    fit_parts(folder, reference if reference.is_file() else None, settings, pictures=False, log=log)
    sides = turnaround_sides(folder, log=log) if placed else None
    result = _finish_and_build(folder, out, name, previews, log)
    result.update(plan=folder / PLAN_FILE if placed else None, turnaround=folder / "turnaround.png" if placed else None, turnaround_sides=sides)
    return result


def _finish_and_build(folder: Path, out, name: str | None, previews: bool, log) -> dict:
    overview_path = finish(folder, log=log)
    info = sheet_layers(folder, name=name, log=log)
    result = {"folder": folder, "breakdown": folder / "breakdown.png", "overview": overview_path, "sheet": info, "package": None, "report": None}
    if out is not None:
        built = build_package(folder, out, previews=previews, log=log)
        result.update(package=built["package"], report=Path(built["folder"]) / "report.html", warnings=built.get("warnings", []))
    return result


# ---------------------------------------------------------------------------------------------------------
# 7. Side, length, colour: what klein cannot be told is done to its pictures by rule (fit_parts)
#
# klein keeps no difference between left and right over three views (0 of 4 tries on Sample A's two different legs),
# it ignores length words (gloves stay elbow-long whatever the words say) and it paints a part in a colour of its
# own now and then. So a part may carry three more keys in parts_plan.json - "side", "length", "colour" (part_keys)
# - and after everything is drawn the layers are cut and shifted to them: nothing is drawn here.
# Which pixel belongs to which limb, and where wrist, elbow, knee and ankle are, comes from the avatar itself
# (body_map: the profile's body rendered with its segments, the bones projected into each view).

SIDES = ("both", "left", "right")
ARM_LENGTHS = ("wrist", "forearm", "elbow", "upper arm")
LEG_LENGTHS = ("ankle", "calf", "knee", "thigh")
# The lengths a kind can be given (the parts editor offers the same; a kind not listed: none). Gloves and sleeves an
# arm's, socks and shoes a leg's, small pieces worn anywhere either.
SLEEVE_KINDS = ("top", "dress", "bodysuit")          # "length" is the length of their SLEEVES, kept from the shoulder
LENGTH_KINDS = {"gloves": ARM_LENGTHS, "top": ARM_LENGTHS, "dress": ARM_LENGTHS, "bodysuit": ARM_LENGTHS,
                "legwear": LEG_LENGTHS, "footwear": LEG_LENGTHS,
                "accessory": ARM_LENGTHS + LEG_LENGTHS, "frill": ARM_LENGTHS + LEG_LENGTHS, "other": ARM_LENGTHS + LEG_LENGTHS}
# Where along the limb a length ends: 0 = shoulder / hip joint, 1 = elbow / knee, 2 = wrist / ankle, 3 = fingertips / sole.
ARM_END = {"wrist": 1.86, "forearm": 1.5, "elbow": 1.06, "upper arm": 0.45}       # a glove: kept from the fingertips up to here
ARM_END_DOWN = {"upper arm": 0.9, "elbow": 1.1, "forearm": 1.5, "wrist": 2.0}     # a sleeve, an arm band: kept from the shoulder down to here
LEG_END = {"ankle": 1.8, "calf": 1.5, "knee": 1.1, "thigh": 0.42}                 # a sock, a boot: kept from the sole up to here
DOWN_WORDS = ("sleeve", "upper arm", "shoulder", "armband", "arm band", "armlet")     # words of a part that hangs from the shoulder, not from the hand
HEM_WIDTH = 2.5         # pixels: the cut edge gets a hem this wide, a little darker than the cloth
LIMBS = ("torso", "left_arm", "right_arm", "left_leg", "right_leg")                 # labels 1..5 of body_map (0: no body)
_LIMB_JOINTS = {"arm": ("shoulder", "elbow", "wrist", "hand_tip"), "leg": ("hip", "knee", "ankle", "sole")}
# The joints of the test avatar (profiles\sample_avatar, arms 45 degrees down) as shares of the figure's box in the
# FRONT view: (x from the figure's centre line in figure heights, y from the top of the head in figure heights).
# Only used when the profile cannot be read or does not fit the template (body_map, source "template").
_JOINT_SHARES = {"shoulder": (0.058, 0.198), "elbow": (0.161, 0.303), "wrist": (0.266, 0.409), "hand_tip": (0.330, 0.473),
                 "hip": (0.043, 0.448), "knee": (0.043, 0.667), "ankle": (0.043, 0.928), "sole": (0.043, 0.999)}
_BODY_MAPS: dict[tuple, dict] = {}


def part_keys(part: dict) -> dict:
    """{"side", "length", "colour"} of a part of the plan (or of parts.json), missing ones at their defaults
    ("both", None, "keep"). ValueError with a Korean sentence for a value that cannot be used."""
    side = str(part.get("side") or "both").strip().lower()
    if side not in SIDES:
        raise ValueError(f"side \"{part.get('side')}\" 는 쓸 수 없습니다. both / left / right 중 하나입니다 (입은 사람 기준).")
    length = part.get("length")
    if isinstance(length, str):
        length = length.strip().lower().replace("_", " ").replace("-", " ")
        length = {"upperarm": "upper arm", "none": None, "null": None, "keep": None, "": None}.get(length, length)
    if length is not None and length not in ARM_LENGTHS + LEG_LENGTHS:
        raise ValueError(f"length \"{part.get('length')}\" 는 쓸 수 없습니다. 장갑·소매: {' / '.join(ARM_LENGTHS)}, 양말·신발: {' / '.join(LEG_LENGTHS)}, 안 자르려면 null.")
    kind = part.get("kind")
    if length is not None and kind in parts.KINDS and length not in LENGTH_KINDS.get(kind, ()):
        allowed = LENGTH_KINDS.get(kind)
        raise ValueError(f"length \"{length}\" 는 kind \"{kind}\" 에 맞지 않습니다. " + (f"이 kind 는 {' / '.join(allowed)} 중 하나입니다." if allowed
                         else "이 kind 는 길이를 맞출 수 없습니다 (null 로 두세요). 길이를 쓸 수 있는 kind: " + ", ".join(LENGTH_KINDS) + "."))
    colour = str(part.get("colour") or "keep").strip().lower()
    if colour not in ("keep", "auto") and not re.fullmatch(r"#[0-9a-f]{6}", colour):
        raise ValueError(f"colour \"{part.get('colour')}\" 는 쓸 수 없습니다. keep / auto / \"#rrggbb\" 중 하나입니다.")
    return {"side": side, "length": length, "colour": colour}


def _limb_of(part: dict) -> str | None:
    """"arm" or "leg" for a part worn on the arms or the legs (by its kind, its length word, then its words), else None."""
    kind = part.get("kind")
    if kind == "gloves":
        return "arm"
    if kind in ("legwear", "footwear"):
        return "leg"
    if kind in SLEEVE_KINDS + ("bottom", "skirt", "neckwear"):
        return None                     # worn on the trunk: its sleeves do not make it an arm's part
    length = part.get("length")
    if length in ARM_LENGTHS:
        return "arm"
    if length in LEG_LENGTHS:
        return "leg"
    text = f" {part.get('words', '')} {part.get('short', '')} ".lower()
    if re.search(r"\b(thighs?|legs?|knees?|ankles?|cal(f|ves)|foot|feet)\b", text):
        return "leg"
    if re.search(r"\b(arms?|wrists?|hands?|elbows?|forearms?|sleeves?)\b", text):
        return "arm"
    return None


def drawn_words(part: dict, turnaround: bool = False) -> str:
    """The words a part is drawn by. A one-sided part is drawn on BOTH sides and said to be so (klein draws a thing
    said to be on one leg on both, on one, or half of it per view - fit_parts keeps the wanted side afterwards);
    only the turnaround, which is one picture of the whole outfit, is told the side."""
    words = str(part["words"])
    side = part.get("side") or "both"
    if side == "both":
        return words
    limb = _limb_of(part)
    if turnaround:
        return words + (f" on her {side} {limb}" if limb else f" on her {side} side")
    return words + (f" (one on each {limb})" if limb else "")


def body_map(sheet_folder, height: int = HEIGHT, source: str | None = None) -> dict:
    """Which limb every pixel of the body template belongs to, and where its joints are, per view of the template:
    {"labels": {view: uint8 array, 0 = no body, 1.. = LIMBS}, "joints": {view: {"left_elbow": [x, y], ...}},
     "source": "profile" | "template"}. Joint names: <left|right>_<shoulder|elbow|wrist|hand_tip|hip|knee|ankle|sole>;
    left and right are the WEARER's (the labels know which half of each picture that is).

    From the avatar profile the template was rendered from (the body's own segments and bones: exact), kept in
    template\\limbs.npz. When the profile cannot be read or its body does not cover the template (another avatar's
    template copied in), from the template alone: joints at fixed shares of the figure's box (_JOINT_SHARES, measured
    on profiles\\sample_avatar), every body pixel given to the nearest limb line. `source`: force one of the two."""
    folder = Path(sheet_folder)
    stamp = (folder / "template" / "body_front.png").stat()
    key = (str(folder.resolve()), height, source, stamp.st_size, stamp.st_mtime_ns)
    if key in _BODY_MAPS:
        return _BODY_MAPS[key]
    cache = folder / "template" / "limbs.npz"
    found = None
    if source is None and cache.is_file():
        try:
            with np.load(cache, allow_pickle=False) as kept:
                info = json.loads(str(kept["info"]))
                if info.get("stamp") == [stamp.st_size, height]:
                    found = {"labels": {view: kept[view] for view in VIEWS}, "joints": info["joints"], "source": info["source"]}
        except (OSError, ValueError, KeyError):
            found = None
    if found is None:
        masks = {view: np.asarray(klein.body_template(folder, view, height).convert("L")) < 246 for view in VIEWS}
        if source != "template":
            try:
                found = _body_from_profile(folder, height, masks)
            except Exception as error:      # no profile, another avatar: the template alone must do
                if source == "profile":
                    raise
                found = None
                _BODY_MAPS[("why", str(folder.resolve()))] = {"error": f"{type(error).__name__}: {error}"}
        if found is None:
            found = _body_from_template(masks)
        if source is None:
            try:
                np.savez_compressed(cache, info=json.dumps({"stamp": [stamp.st_size, height], "joints": found["joints"], "source": found["source"]}),
                                    **found["labels"])
            except OSError:
                pass
    _BODY_MAPS[key] = found
    return found


def _body_from_profile(folder: Path, height: int, masks: dict[str, np.ndarray]) -> dict:
    from . import sheet
    from .fit import SEGMENTS, Fitter
    from .profile import Profile
    from .settings import ROOT, load
    from .verify import node_moves

    info = json.loads((folder / "sheet.json").read_text(encoding="utf-8")) if (folder / "sheet.json").is_file() else {}
    profile = Profile(ROOT / "profiles" / (info.get("profile") or load()["default_profile"]))
    arms_down = float(info.get("arms_down", sheet.ARMS_DOWN))
    fitter = Fitter.avatar_only(profile, log=lambda text: None)
    body = sheet.Body(fitter, arms_down)
    windows = body.windows(height)
    group = np.ones(len(SEGMENTS), dtype=np.uint8)
    for index, name in enumerate(SEGMENTS):
        side = name.split("_")[0]
        if side in ("left", "right"):
            limb = "leg" if any(word in name for word in ("leg", "foot", "toes")) else "arm"
            group[index] = 1 + LIMBS.index(f"{side}_{limb}")
    moves = node_moves(profile, {"left_upper_arm": ("z", -arms_down), "right_upper_arm": ("z", arms_down)})
    bones = {"shoulder": "upper_arm", "elbow": "lower_arm", "wrist": "hand", "hip": "upper_leg", "knee": "lower_leg", "ankle": "foot"}
    names, points = [], []
    for side in ("left", "right"):
        for joint, bone in bones.items():
            node = profile.humanoid.get(f"{side}_{bone}")
            if node is None:
                raise RuntimeError(f"the profile has no {side}_{bone} bone")
            names.append(f"{side}_{joint}")
            points.append((moves[node] @ np.append(profile.position(node), 1.0))[:3])
    out = {"labels": {}, "joints": {}, "source": "profile"}
    for view in VIEWS:
        window = windows[view]
        if (window.height, window.width) != masks[view].shape:
            raise RuntimeError(f"the profile's {view} view is {window.width}x{window.height}, the template's {masks[view].shape[1]}x{masks[view].shape[0]}")
        seen = body.seen(view, window)
        hit = seen.triangle >= 0
        labels = np.where(hit, group[fitter.av_triangle_segment[np.maximum(seen.triangle, 0)]], 0).astype(np.uint8)
        both = (hit & masks[view]).sum() / max((hit | masks[view]).sum(), 1)
        if both < 0.93:
            raise RuntimeError(f"the profile's body covers the template's {view} view only {both:.0%}")
        u, v, _ = window.to_pixels(view, np.array(points))
        joints = {name: [float(x), float(y)] for name, x, y in zip(names, u, v)}
        _limb_ends(labels, joints)
        out["labels"][view], out["joints"][view] = labels, joints
    return out


def _limb_ends(labels: np.ndarray, joints: dict) -> None:
    """Adds <side>_hand_tip and <side>_sole to the joints of one view: where the limb's pixels end beyond wrist and ankle."""
    for side in ("left", "right"):
        for limb, (first, middle, last, end) in _LIMB_JOINTS.items():
            a, b = np.array(joints[f"{side}_{middle}"]), np.array(joints[f"{side}_{last}"])
            along = (b - a) / max(float(np.linalg.norm(b - a)), 1e-6)
            rows, columns = np.nonzero(labels == 1 + LIMBS.index(f"{side}_{limb}"))
            reach = 0.45 * float(np.linalg.norm(b - a))
            if len(rows) >= 50:
                reach = max(float(((np.stack([columns, rows], axis=1) - b) @ along).max()), 4.0)
            joints[f"{side}_{end}"] = [float(value) for value in b + along * reach]


def _body_from_template(masks: dict[str, np.ndarray]) -> dict:
    """body_map without the avatar: joints at fixed shares of the figure's box, pixels to the nearest limb line."""
    out = {"labels": {}, "joints": {}, "source": "template"}
    for view, mask in masks.items():
        rows = np.nonzero(mask.any(axis=1))[0]
        top, tall = int(rows[0]), int(rows[-1] - rows[0])
        neck = top + int(0.13 * tall)
        columns = np.nonzero(mask[neck])[0]
        centre = float(columns.mean()) if len(columns) else mask.shape[1] / 2.0
        joints = {}
        for side in ("left", "right"):
            # front view: the wearer's left is the picture's right; back view: the picture's left; side view: on the centre line
            sign = {"front": 1.0, "back": -1.0, "left": 0.0}[view] * (1.0 if side == "left" else -1.0)
            for joint, (x, y) in _JOINT_SHARES.items():
                joints[f"{side}_{joint}"] = [centre + sign * x * tall, top + y * tall]
        lines = {"torso": [(centre, top), (centre, top + _JOINT_SHARES["hip"][1] * tall)]}
        for side in ("left", "right"):
            for limb, chain in _LIMB_JOINTS.items():
                lines[f"{side}_{limb}"] = [tuple(joints[f"{side}_{joint}"]) for joint in chain]
        ys, xs = np.nonzero(mask)
        points = np.stack([xs, ys], axis=1).astype(np.float64)
        best, label = np.full(len(points), np.inf), np.zeros(len(points), dtype=np.uint8)
        for name, line in lines.items():
            if view == "left" and name.startswith("right_"):
                continue                # the side view shows the left limbs in front
            for a, b in zip(line[:-1], line[1:]):
                a, b = np.array(a), np.array(b)
                span = b - a
                t = np.clip(((points - a) @ span) / max(float(span @ span), 1e-6), 0.0, 1.0)
                distance = np.linalg.norm(points - (a + t[:, None] * span), axis=1) * (0.8 if name == "torso" else 1.0)
                nearer = distance < best
                best[nearer], label[nearer] = distance[nearer], 1 + LIMBS.index(name)
        labels = np.zeros(mask.shape, dtype=np.uint8)
        labels[ys, xs] = label
        out["labels"][view], out["joints"][view] = labels, joints
    return out


def cut_line(found: dict, view: str, limb: str, length: str, down: bool = False) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Where a length ends on one limb in one view: ((x, y) on the limb's axis, (dx, dy) the unit direction of the limb
    there, pointing to the hand or foot). `limb`: "left_arm" ...; `down`: the part hangs from the shoulder (ARM_END_DOWN)."""
    side, pair = limb.split("_")
    table = (ARM_END_DOWN if down else ARM_END) if pair == "arm" else LEG_END
    if length not in table:
        return None
    joints = found["joints"][view]
    chain = [np.array(joints[f"{side}_{joint}"]) for joint in _LIMB_JOINTS[pair]]
    place = min(max(table[length], 0.0), 2.999)
    a, b = chain[int(place)], chain[int(place) + 1]
    span = b - a
    size = float(np.linalg.norm(span))
    if size < 1.0:
        return None
    point = a + span * (place - int(place))
    return (float(point[0]), float(point[1])), (float(span[0] / size), float(span[1] / size))


def _left_half(found: dict, view: str, pair: str | None) -> np.ndarray | None:
    """Bool picture: True where a pixel belongs to the wearer's LEFT limb of a pair ("arm", "leg": the nearer of the
    two limbs, so a leg that crosses the centre line stays whole) or, without a pair, to the left half of the body
    (split at the centre line). None for the side view: there one limb stands in front of the other."""
    from scipy import ndimage

    if view == "left":
        return None
    labels, joints = found["labels"][view], found["joints"][view]
    if pair:
        left, right = (labels == 1 + LIMBS.index(f"{side}_{pair}") for side in ("left", "right"))
        if left.sum() >= 50 and right.sum() >= 50:
            return ndimage.distance_transform_edt(~left) <= ndimage.distance_transform_edt(~right)
    centre = (joints["left_shoulder"][0] + joints["right_shoulder"][0] + joints["left_hip"][0] + joints["right_hip"][0]) / 4.0
    columns = np.arange(labels.shape[1])[None, :].repeat(labels.shape[0], axis=0)
    return columns > centre if joints["left_shoulder"][0] > joints["right_shoulder"][0] else columns < centre


def _pair_of(part: dict, layers: dict[str, np.ndarray], found: dict) -> str | None:
    """The limbs a part is worn on: said by the part (_limb_of), else measured - "leg" or "arm" when at least 60 % of
    its cloth in the front and back views lies on or beside those limbs rather than the trunk."""
    from scipy import ndimage

    pair = _limb_of(part)
    if pair:
        return pair
    count = {"arm": 0, "leg": 0, "torso": 0}
    for view in ("front", "back"):
        if view not in layers:
            continue
        labels = found["labels"][view]
        _, nearest = ndimage.distance_transform_edt(labels == 0, return_indices=True)
        cloth = layers[view][..., 3] > 128
        near = labels[nearest[0][cloth], nearest[1][cloth]]
        count["torso"] += int((near == 1).sum())
        count["arm"] += int(((near == 2) | (near == 3)).sum())
        count["leg"] += int(((near == 4) | (near == 5)).sum())
    total = sum(count.values())
    return next((pair for pair in ("arm", "leg") if total and count[pair] >= 0.6 * total), None)


def one_side(layers: dict[str, np.ndarray], found: dict, side: str, pair: str | None) -> dict[str, float]:
    """Keeps only the wearer's `side` ("left" / "right") of a part's layers {view: RGBA array}, in place; returns the
    share of each view's cloth that went. Front and back views only: the side view shows one limb in front of the
    other and stands for whichever side is asked for."""
    removed = {}
    for view, pixels in layers.items():
        left = _left_half(found, view, pair)
        if left is None:
            continue
        cloth = pixels[..., 3] > 128
        gone = cloth & (~left if side == "left" else left)
        removed[view] = round(float(gone.sum()) / max(int(cloth.sum()), 1), 3)
        pixels[gone, 3] = 0
    return removed


def cut_length(layers: dict[str, np.ndarray], found: dict, pair: str, length: str, down: bool = False, limb_only: bool = False) -> dict[str, dict]:
    """Shortens a part's layers {view: RGBA array} to `length` in place: on each limb of the pair, cloth beyond the
    line across the limb at that height goes (beyond = towards the trunk; with `down` towards the hand), and the new
    edge gets a straight hem. `limb_only`: only cloth that lies on or beside that limb is looked at (the nearest
    body pixel is the limb's) - for a jacket's sleeves, so that the line across the arm does not cut its body.
    Returns per view {"removed": share of the cloth, "short": True when the drawn part ends well before the line -
    a part cannot be made longer}."""
    from scipy import ndimage

    report = {}
    for view, pixels in layers.items():
        cloth = pixels[..., 3] > 128
        total = int(cloth.sum())
        if total < 30:
            continue
        whole = cloth
        if limb_only:
            labels = found["labels"][view]
            _, nearest = ndimage.distance_transform_edt(labels == 0, return_indices=True)
            near = labels[nearest[0], nearest[1]]
            cloth = cloth & np.isin(near, [1 + LIMBS.index(f"{side}_{pair}") for side in ("left", "right")])
        left = _left_half(found, view, pair)
        ys, xs = np.mgrid[0:cloth.shape[0], 0:cloth.shape[1]]
        gone, hem, short = np.zeros_like(cloth), np.zeros_like(cloth), []
        for side in ("left", "right"):
            if left is None and side == "right":
                continue                                    # side view: one line, the near limb's
            line = cut_line(found, view, f"{side}_{pair}", length, down)
            if line is None:
                continue
            (px, py), (dx, dy) = line
            mine = cloth if left is None else cloth & (left if side == "left" else ~left)
            if mine.sum() < 30:
                continue
            along = ((xs - px) * dx + (ys - py) * dy) * (-1.0 if down else 1.0)       # > 0: the side that is kept
            beyond = mine & (along < 0)
            if limb_only and beyond.any():
                # what hung on the cut cloth and lies beyond the line too, but beside the limb (the edge of a wide
                # cuff over the hip): pieces left with no cloth on the kept side of the line go with it
                rest = (whole if left is None else whole & (left if side == "left" else ~left)) & ~beyond
                pieces, count = ndimage.label(rest)
                touching = np.unique(pieces[ndimage.binary_dilation(beyond, iterations=2) & rest])
                for piece in touching[touching > 0]:
                    there = pieces == piece
                    if float(along[there].max()) < 0:
                        beyond |= there
            gone |= beyond
            # the hem only where cloth really was cut through (cloth on both sides of the line)
            hem |= mine & (along >= 0) & (along < HEM_WIDTH) & ndimage.binary_dilation(beyond, iterations=2)
            chain = [np.array(found["joints"][view][f"{side}_{joint}"]) for joint in _LIMB_JOINTS[pair]]
            unit = float(np.linalg.norm(chain[1] - chain[0]))
            if beyond.sum() < 0.005 * mine.sum() and float(along[mine].min()) > 0.15 * unit:
                short.append(side)
        pixels[gone, 3] = 0
        pixels[hem, :3] = (pixels[hem, :3].astype(np.float32) * 0.72).astype(np.uint8)
        report[view] = {"removed": round(float(gone.sum()) / total, 3), "short": bool(short)}
    return report


# ---- colour ---------------------------------------------------------------------------------------------------
# "colour": "auto" has to find the part in the illustration without a model that knows garments. What there is:
# (a) the heights of the body the drawn part covers, laid loosely on the illustration's figure (its pose is not the
# mannequin's, so only heights - and those widened); (b) the colour word in the part's words or tags, which says
# which of the colours found at those heights is the part's; (c) the tagger's faint "<colour> <garment>" scores
# when the words name no colour. Without a colour word nothing is done: at one height of a figure there are skin,
# hair and three garments, and the largest colour there is more often not the part. With a word, the worst that
# happens is another thing of the same colour name (white bandages taking the white of the shirt).

def _between(hue: float, low: float, high: float) -> bool:
    return low <= hue <= high if low <= high else (hue >= low or hue <= high)


# colour name -> does (hue in degrees, saturation, value) show it? Generous: they pick among a handful of colours.
_COLOUR_TESTS = {
    "black": lambda h, s, v: v <= 0.30 or (s <= 0.25 and v <= 0.38),
    "white": lambda h, s, v: s <= 0.14 and v >= 0.82,
    "grey": lambda h, s, v: s <= 0.2 and 0.2 <= v <= 0.86,
    "red": lambda h, s, v: _between(h, 338, 16) and s >= 0.45 and v >= 0.3,
    "pink": lambda h, s, v: _between(h, 295, 12) and 0.1 <= s <= 0.7 and v >= 0.6,
    "orange": lambda h, s, v: _between(h, 12, 42) and s >= 0.45 and v >= 0.55,
    "brown": lambda h, s, v: _between(h, 5, 45) and s >= 0.25 and 0.12 <= v <= 0.72,
    "beige": lambda h, s, v: _between(h, 15, 62) and 0.06 <= s <= 0.42 and v >= 0.6,
    "yellow": lambda h, s, v: _between(h, 38, 70) and s >= 0.3 and v >= 0.5,
    "green": lambda h, s, v: _between(h, 70, 168) and s >= 0.18 and v >= 0.15,
    "teal": lambda h, s, v: _between(h, 150, 202) and s >= 0.18 and v >= 0.18,
    "blue": lambda h, s, v: _between(h, 195, 265) and s >= 0.18 and v >= 0.36,       # darker: "navy" (or "dark blue")
    "navy": lambda h, s, v: _between(h, 200, 270) and s >= 0.2 and 0.06 <= v <= 0.52,
    "purple": lambda h, s, v: _between(h, 255, 318) and s >= 0.18 and v >= 0.15,
    "magenta": lambda h, s, v: _between(h, 285, 340) and s >= 0.35 and v >= 0.4,
}
_COLOUR_SAME = {"gray": "grey", "silver": "grey", "charcoal": "grey", "crimson": "red", "scarlet": "red", "maroon": "red", "rose": "pink",
                "gold": "yellow", "golden": "yellow", "blonde": "yellow", "cream": "beige", "ivory": "beige", "tan": "beige", "khaki": "beige",
                "aqua": "teal", "turquoise": "teal", "cyan": "teal", "periwinkle": "blue", "indigo": "navy", "violet": "purple",
                "lavender": "purple", "lilac": "purple"}
_SHADE_WORDS = {"dark": (0.0, 0.55), "deep": (0.0, 0.55), "light": (0.55, 1.0), "pale": (0.6, 1.0)}
AUTO_SHARE = 0.03       # of the figure's pixels at the part's heights: under this a colour is not "found in the illustration"
AUTO_SAME = 7.0         # colour distance (CIE Lab) under which the drawn part already has the wanted colour
BAND_MARGIN = 0.06      # of the figure's height: how far the heights are widened when laid on the illustration
SHIFT_NEAR, SHIFT_FAR = 30.0, 55.0      # Lab distance from the part's main colour: shifted fully / not at all (white trim on a blue jacket stays)


def _hsv(rgb) -> tuple[float, float, float]:
    import colorsys

    hue, saturation, value = colorsys.rgb_to_hsv(*(float(channel) / 255.0 for channel in rgb))
    return hue * 360.0, saturation, value


def colour_named(rgb, word: str, shade: str | None = None) -> bool:
    """Does an RGB colour show the colour a word names ("grey", with shade "dark")?"""
    test = _COLOUR_TESTS.get(_COLOUR_SAME.get(word, word))
    if test is None:
        return False
    hue, saturation, value = _hsv(rgb)
    if word == "blue" and shade in ("dark", "deep"):
        return bool(_COLOUR_TESTS["navy"](hue, saturation, value))
    low, high = _SHADE_WORDS.get(shade or "", (0.0, 1.0))
    return bool(test(hue, saturation, value)) and (shade is None or word in ("black", "white") or low <= value <= high)


def colour_word(text: str) -> tuple[str, str | None] | None:
    """(colour word, "dark" | "light" | ... | None) of a part's words: the first colour named before "with" or a comma
    (the garment's own colour, not its trim's), else the first anywhere."""
    text = str(text).lower()
    head = re.split(r"\bwith\b|,", text)[0]
    for piece in (head, text):
        tokens = re.findall(r"[a-z]+", piece)
        for index, token in enumerate(tokens):
            if token in _COLOUR_TESTS or token in _COLOUR_SAME:
                shade = tokens[index - 1] if index and tokens[index - 1] in _SHADE_WORDS else None
                return token, shade
    return None


def _two_colours(text: str) -> bool:
    """True for words whose garment is named with two colours at once ("red-and-white rope", "black and white
    striped sash"): no single colour to move it to."""
    head = re.split(r"\bwith\b|,", str(text).lower())[0]
    tokens = re.findall(r"[a-z]+", head)
    known = lambda token: token in _COLOUR_TESTS or token in _COLOUR_SAME      # noqa: E731
    return any(known(a) and b == "and" and known(c) for a, b, c in zip(tokens, tokens[1:], tokens[2:]))


def _clusters(lab: np.ndarray, count: int = 8, rounds: int = 12, members: bool = False) -> list[tuple]:
    """[(median Lab, share of the pixels)] of the `count` colour groups of Lab pixels (N, 3), largest first
    (`members`: with the group's pixels as a third item). Plain k-means from farthest-point starts: the same
    pixels always give the same groups."""
    if len(lab) > 12000:
        lab = lab[:: len(lab) // 12000 + 1]
    count = min(count, len(lab))
    if count < 1:
        return []
    centres = [np.median(lab, axis=0)]
    for _ in range(count - 1):
        distance = np.min([((lab - centre) ** 2).sum(axis=1) for centre in centres], axis=0)
        centres.append(lab[int(np.argmax(distance))])
    centres = np.array(centres, dtype=np.float64)
    for _ in range(rounds):
        nearest = np.argmin(((lab[:, None, :] - centres[None]) ** 2).sum(axis=2), axis=1)
        for index in range(count):
            if (nearest == index).any():
                centres[index] = lab[nearest == index].mean(axis=0)
    nearest = np.argmin(((lab[:, None, :] - centres[None]) ** 2).sum(axis=2), axis=1)
    groups = [(np.median(lab[nearest == index], axis=0), float((nearest == index).mean())) + ((lab[nearest == index],) if members else ())
              for index in range(count) if (nearest == index).any()]
    return sorted(groups, key=lambda group: -group[1])


def illustration_colours(illustration, band: tuple[float, float] = (0.0, 1.0), count: int = 8) -> list[dict]:
    """The colours of a character illustration at some heights of its figure: [{"rgb", "lab", "share"}], largest
    first. `band`: (from, to) as shares of the figure's height, 0 = its top, 1 = its bottom (klein.figure_mask finds
    the figure). Loose on purpose: hair, ears and a halo make the figure taller than the body."""
    picture = Image.open(illustration)
    if max(picture.size) > 1024:
        picture = picture.copy()
        picture.thumbnail((1024, 1024))
    mask = klein.figure_mask(picture)
    rows = np.nonzero(mask.sum(axis=1) >= 3)[0]
    if not len(rows):
        return []
    top, tall = int(rows[0]), int(rows[-1] - rows[0])
    y0, y1 = max(top + int(band[0] * tall), 0), top + int(band[1] * tall) + 1
    pixels = np.asarray(picture.convert("RGB"))[y0:y1][mask[y0:y1]]
    if len(pixels) < 50:
        return []
    return [{"lab": [round(float(v), 1) for v in lab], "rgb": [int(v) for v in klein.lab_to_rgb(lab)], "share": round(share, 3), "pixels": inside}
            for lab, share, inside in _clusters(klein.rgb_to_lab(pixels), count, members=True)]


def _is_skin(rgb) -> bool:
    hue, saturation, value = _hsv(rgb)
    return _between(hue, 5, 45) and 0.08 <= saturation <= 0.45 and value >= 0.78


def _hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(v) for v in rgb))


def main_colour(layers: dict[str, np.ndarray], word: tuple[str, str | None] | None = None) -> np.ndarray | None:
    """The main colour (Lab) of a part's cloth over all its views: the largest colour group that shows the part's
    colour word and holds at least 10 % of the cloth (a blue jacket's blue, not its large white collar); without a
    word, or when no group shows it (drawn in another colour altogether), the largest group."""
    cloth = [pixels[pixels[..., 3] > 128][:, :3] for pixels in layers.values()]
    cloth = np.concatenate(cloth) if cloth else np.zeros((0, 3), dtype=np.uint8)
    if len(cloth) < 30:
        return None
    groups = _clusters(klein.rgb_to_lab(cloth), 4)
    if word:
        for lab, share in groups:
            if share >= 0.1 and colour_named(klein.lab_to_rgb(lab), *word):
                return lab
    return groups[0][0]


def auto_colour(part: dict, illustration, band: tuple[float, float], scores: dict | None = None, drawn=None) -> dict:
    """The colour a part has in the illustration, or why it is not known: {"rgb": [r, g, b] | None, "why": Korean,
    "word", "from": "words" | "tags" | "tagger", "share", "candidates"}. See the note above for the method.
    `drawn`: the part's main colour as drawn (Lab) - of several colours of the illustration that fit the word, the
    one nearest to it is the part's when the drawn colour fits the word too (a blue dress drawn blue: its own blue,
    not the larger dark blue of the shadows)."""
    if _two_colours(part.get("words", "")):
        return {"rgb": None, "word": None, "from": None, "why": "words 가 두 가지 색(…and…)으로 된 파츠라 한 색으로 옮길 수 없습니다"}
    word, source = colour_word(part.get("words", "")), "words"
    if word is None:
        for tag in part.get("tags", []):
            word, source = colour_word(tag), "tags"
            if word:
                break
    if word is None and scores:
        keys = _part_keys(part)
        best: dict[str, float] = {}
        for tag, score in scores.items():
            read = _read_tag(tag)
            if read and read[0] in keys:
                colours, _ = _split_before(read[2])
                if len(colours) == 1:
                    best[colours[0]] = max(best.get(colours[0], 0.0), float(score))
        ranked = sorted(best.items(), key=lambda item: -item[1])
        if ranked and ranked[0][1] >= 0.02 and (len(ranked) == 1 or ranked[0][1] >= 2.0 * ranked[1][1]):
            word, source = (ranked[0][0], None), "tagger"
    out = {"rgb": None, "word": " ".join(filter(None, reversed(word))) if word else None, "from": source if word else None}
    if word is None:
        out["why"] = "words 에도 태그에도 색 이름이 없어 원화의 어느 색이 이 파츠인지 알 수 없습니다"
        return out
    found = illustration_colours(illustration, (max(band[0] - BAND_MARGIN, 0.0), min(band[1] + BAND_MARGIN, 1.0)))
    out["candidates"] = [{"rgb": _hex(item["rgb"]), "share": item["share"]} for item in found]
    if not found:
        out["why"] = "원화에서 인물을 찾지 못했습니다"
        return out
    # Every pixel at those heights that shows the word itself (not the medians of the groups above: a group holds
    # whatever is near in colour, and its median is nobody's colour), then the shades among them.
    pixels = np.concatenate([item["pixels"] for item in found])
    pixels = pixels[:: len(pixels) // 6000 + 1]
    colours = klein.lab_to_rgb(pixels)
    skin_too = word[0] in ("beige", "pink", "orange")
    named = np.array([colour_named(rgb, *word) and (skin_too or not _is_skin(rgb)) for rgb in colours], dtype=bool)
    if named.mean() < AUTO_SHARE and word[1]:
        named = np.array([colour_named(rgb, word[0]) and (skin_too or not _is_skin(rgb)) for rgb in colours], dtype=bool)   # "dark grey" shown as plain grey
    share = float(named.mean())
    if share < AUTO_SHARE:
        out["why"] = f"원화의 그 높이에서 '{out['word']}' 에 해당하는 색을 찾지 못했습니다 (그 높이의 {share:.1%})"
        return out
    shades = [(lab, part_share) for lab, part_share in _clusters(pixels[named], 3) if part_share >= 0.2]
    how = "가장 넓은 색조"
    best = shades[0]
    if _COLOUR_SAME.get(word[0], word[0]) in ("black", "white", "grey"):
        # of several: the least coloured one. Dark brown hair passes for "black" too, a real black is neutral.
        best, how = min(shades, key=lambda item: float(np.hypot(item[0][1], item[0][2]))), "가장 무채색인 색조"
    elif drawn is not None and len(shades) > 1 and colour_named(klein.lab_to_rgb(np.asarray(drawn)), *word):
        best, how = min(shades, key=lambda item: float(np.linalg.norm(item[0] - np.asarray(drawn)))), "그린 색과 가장 가까운 색조"
    out["shades"] = [{"rgb": _hex(klein.lab_to_rgb(lab)), "share": round(share * part_share, 3)} for lab, part_share in shades]
    out.update(rgb=[int(v) for v in klein.lab_to_rgb(best[0])], share=round(share * best[1], 3),
               why=f"원화의 그 높이에서 '{out['word']}' 로 보이는 부분(그 높이의 {share:.0%}) 가운데 {how}")
    return out


def recoloured(pixels: np.ndarray, source_lab, target_lab) -> np.ndarray:
    """An RGBA layer with its main colour `source_lab` moved to `target_lab` (CIE Lab), shading and pattern kept:
    lightness is stretched towards the target (black stays black when darkening, white stays white when
    lightening), the hue is turned and the chroma scaled (a grey source: the target's tint is added). Pixels far
    from the main colour - trim of another colour - are left as they are (SHIFT_NEAR .. SHIFT_FAR)."""
    out = pixels.copy()
    cloth = pixels[..., 3] > 0
    if not cloth.any():
        return out
    lab = klein.rgb_to_lab(pixels[cloth][:, :3])
    source, target = np.asarray(source_lab, dtype=np.float64), np.asarray(target_lab, dtype=np.float64)
    away = np.sqrt((0.35 * (lab[:, 0] - source[0])) ** 2 + (lab[:, 1] - source[1]) ** 2 + (lab[:, 2] - source[2]) ** 2)
    weight = np.clip((SHIFT_FAR - away) / (SHIFT_FAR - SHIFT_NEAR), 0.0, 1.0)
    moved = lab.copy()
    if target[0] <= source[0]:
        moved[:, 0] = lab[:, 0] * target[0] / max(source[0], 1.0)
    else:
        moved[:, 0] = 100.0 - (100.0 - lab[:, 0]) * (100.0 - target[0]) / max(100.0 - source[0], 1.0)
    chroma_s, chroma_t = float(np.hypot(source[1], source[2])), float(np.hypot(target[1], target[2]))
    if chroma_s >= 10.0 and chroma_t >= 10.0:
        turn = np.arctan2(target[2], target[1]) - np.arctan2(source[2], source[1])
        scale = min(max(chroma_t / chroma_s, 0.25), 4.0)
        cos, sin = np.cos(turn) * scale, np.sin(turn) * scale
        moved[:, 1] = lab[:, 1] * cos - lab[:, 2] * sin
        moved[:, 2] = lab[:, 1] * sin + lab[:, 2] * cos
    else:
        moved[:, 1:] = lab[:, 1:] + (target[1:] - source[1:])
    mixed = lab + (moved - lab) * weight[:, None]
    rgb = out[..., :3]
    rgb[cloth] = klein.lab_to_rgb(mixed)
    return out


def _band(layers: dict[str, np.ndarray], bases: dict[str, Image.Image]) -> tuple[float, float] | None:
    """The heights of the figure a part's cloth covers (front view first): (from, to), 0 = top of the head, 1 = soles."""
    for view in ("front", "back", "left"):
        if view not in layers:
            continue
        rows = np.nonzero((layers[view][..., 3] > 128).sum(axis=1) >= 3)[0]
        if len(rows):
            _, top, bottom, _ = _figure(bases[view])
            return (max((rows[0] - top) / max(bottom - top, 1), 0.0), min((rows[-1] - top) / max(bottom - top, 1), 1.0))
    return None


def _layer_file(home: Path, view: str) -> Path:
    """A part's layer as it was drawn and cleaned, before fit_parts cut and shifted it (full_<view>.png beside
    layer_<view>.png, written by fit_parts) - what every step that works on the layers starts from."""
    full = home / f"full_{view}.png"
    return full if full.is_file() else home / f"layer_{view}.png"


def fit_parts(sheet_folder, illustration=None, settings: dict | None = None, *, pictures: bool = True, log=print) -> dict:
    """The plan's "side", "length" and "colour" applied to the part layers (parts\\NN_slug\\layer_<view>.png): rules
    only, nothing is drawn, a second or two per part. Returns {part id: {"side": {...}, "length": {...}, "colour": {...}, "notes": [...]}}.

      side    "left" / "right" (the wearer's): front and back views keep only that side - by limb for a part worn
              on arms or legs (body_map: the nearer of the two limbs), at the body's centre line otherwise.
      length  cut across the limb at that height (cut_line), a straight edge with a hem; only ever shorter.
      colour  "#rrggbb" or "auto" (auto_colour: from the illustration, by the part's colour word; left alone with
              a note when unsure): the part's main colour is moved there (recoloured).

    The keys are read from parts_plan.json (by part id) and, where there is no plan, from the part's entry in
    parts.json; they are written into parts.json. The layers as drawn are kept as full_<view>.png, so the keys can
    be changed and this run again without drawing anything. `pictures` False (a sheet that was read): the part's
    own pictures front|side|back.png are the sheet's and stay untouched."""
    folder = Path(sheet_folder)
    data = parts.load(folder)
    plan_parts = {part["id"]: part for part in read_plan(folder)["parts"]} if (folder / PLAN_FILE).is_file() else {}
    state = _state(folder)
    illustration = illustration or state.get("illustration") or (folder / "parts" / "reference.png")
    template, cells = template3(folder)
    bases = {view: template.crop((x0, 0, x1, template.height)) for view, (x0, x1) in cells.items()}
    scores = None
    if (folder / "parts_tags.json").is_file():
        scores = json.loads((folder / "parts_tags.json").read_text(encoding="utf-8")).get("colour_scores")
    elif settings and (Path(settings.get("tagger_dir", "")) / "model.onnx").is_file() and Path(str(illustration)).is_file():
        wanted = [part for part in plan_parts.values() if part.get("colour") == "auto" and colour_word(part.get("words", "")) is None]
        if wanted:
            scores = colour_scores(illustration, settings)
    names = {"front": "정면", "left": "측면", "back": "후면"}
    side_ko = {"left": "왼쪽", "right": "오른쪽"}
    report = {}
    found = None
    for entry in data["parts"]:
        home = folder / "parts" / entry["folder"]
        from_plan = {key: value for key, value in plan_parts.get(entry["id"], {}).items() if key in ("side", "length", "colour", "kind", "words", "short", "tags")}
        try:
            keys = part_keys({**entry, **from_plan})
        except ValueError as error:
            raise RuntimeError(f"파츠 {entry['id']}: {error}") from None
        entry.update(keys)
        if not entry.get("on_body") or not (home / "layer_front.png").is_file():
            continue
        part = {**entry, **from_plan}
        part.setdefault("words", _sheet_noun(entry))
        plain = keys == {"side": "both", "length": None, "colour": "keep"}
        kept = any((home / f"full_{view}.png").is_file() for view in VIEWS)
        record = state["parts"].setdefault(entry["id"], {})
        record["notes"] = [note for note in record.get("notes", []) if not note.startswith("맞춤: ")]
        record.pop("fit", None)
        if plain and not kept:
            continue
        layers = {}
        for view in VIEWS:
            if not (home / f"layer_{view}.png").is_file():
                continue
            if not (home / f"full_{view}.png").is_file():
                Image.open(home / f"layer_{view}.png").save(home / f"full_{view}.png")
            layers[view] = np.asarray(Image.open(home / f"full_{view}.png").convert("RGBA")).copy()
        mine: dict = {"notes": []}
        if found is None and (keys["side"] != "both" or keys["length"]):
            found = body_map(folder)
        if keys["side"] != "both":
            pair = _pair_of(part, layers, found)
            mine["side"] = {"side": keys["side"], "by": pair or "centre", "removed": one_side(layers, found, keys["side"], pair)}
            where = {"arm": "팔", "leg": "다리"}.get(pair, "몸 가운데 선")
            mine["notes"].append(f"맞춤: 입은 사람의 {side_ko[keys['side']]}만 남겼습니다 ({where} 기준, 정면·후면). 측면 그림은 그대로입니다.")
        if keys["length"]:
            pair = "arm" if keys["length"] in ARM_LENGTHS else "leg"
            sleeves = part.get("kind") in SLEEVE_KINDS
            down = pair == "arm" and (sleeves or any(word in str(part.get("words", "")).lower() for word in DOWN_WORDS))
            cut = cut_length(layers, found, pair, keys["length"], down, limb_only=part.get("kind") not in ("gloves", "legwear", "footwear"))
            mine["length"] = {"length": keys["length"], "from": "shoulder" if down else ("hand" if pair == "arm" else "foot"), "views": cut}
            gone = ", ".join(f"{names[view]} {value['removed']:.0%}" for view, value in cut.items() if value["removed"])
            if gone:
                mine["notes"].append(f"맞춤: 길이를 {keys['length']} 까지로 잘랐습니다 ({'어깨에서' if down else '손끝에서' if pair == 'arm' else '발끝에서'} 그 높이까지 남김"
                                     f"; 잘라낸 양 {gone}).")
            short = [names[view] for view, value in cut.items() if value["short"]]
            if short:
                mine["notes"].append(f"맞춤: 그려진 파츠가 지정한 길이({keys['length']})보다 짧습니다 ({', '.join(short)}). 늘이지는 못하므로 그대로 두었습니다.")
            elif not gone:
                mine["notes"].append(f"맞춤: 길이는 이미 {keys['length']} 까지라 자를 것이 없었습니다.")
        if keys["colour"] != "keep":
            word = colour_word(part.get("words", ""))
            source = main_colour(layers, word)
            target, why = None, ""
            if keys["colour"] == "auto":
                band = _band(layers, bases)
                if source is None or band is None or not Path(str(illustration)).is_file():
                    guess = {"rgb": None, "why": "파츠 그림이 비었거나 원화가 없습니다"}
                else:
                    guess = auto_colour(part, illustration, band, scores, source)
                mine["colour"] = {"wanted": "auto", **{key: value for key, value in guess.items() if key != "rgb"}, "target": _hex(guess["rgb"]) if guess["rgb"] else None}
                target, why = guess["rgb"], guess["why"]
                if target is None:
                    mine["notes"].append(f"맞춤: 색(auto)은 그대로 두었습니다 - {why}.")
            else:
                target = [int(keys["colour"][index:index + 2], 16) for index in (1, 3, 5)]
                mine["colour"] = {"wanted": keys["colour"], "target": keys["colour"]}
            if target is not None and source is not None:
                goal = klein.rgb_to_lab(np.array(target))
                far = float(np.linalg.norm(goal - source))
                mine["colour"].update(drawn=_hex(klein.lab_to_rgb(source)), distance=round(far, 1))
                if far < AUTO_SAME:
                    mine["notes"].append(f"맞춤: 색은 이미 원하는 색({_hex(target)})과 거의 같아 그대로 두었습니다.")
                else:
                    for view in layers:
                        layers[view] = recoloured(layers[view], source, goal)
                    mine["colour"]["applied"] = True
                    mine["notes"].append(f"맞춤: 색을 {_hex(klein.lab_to_rgb(source))} 에서 {_hex(target)} 로 옮겼습니다" + (f" ({why})" if why else "") + ". 무늬와 명암은 그대로입니다.")
        pictures_out = {view: Image.fromarray(pixels, "RGBA") for view, pixels in layers.items()}
        if pictures and len(pictures_out) == len(VIEWS):
            views = _write_layers(home, pictures_out, fitted=True)
            pairs = 1 if keys["side"] != "both" else 2 if entry.get("kind") in ("legwear", "footwear", "gloves") else None
            _carry_counts(entry, views)
            for view in views.values():
                view["count"] = pairs or view["count"]
            entry["views"] = views
        else:
            for view, picture in pictures_out.items():
                picture.save(home / f"layer_{view}.png")
        record["notes"] += mine["notes"]
        record["fit"] = {key: value for key, value in mine.items() if key != "notes"}
        report[entry["id"]] = mine
        for note in mine["notes"]:
            log(f"파츠 {entry['id']} {entry.get('name_ko', '')}: {note}")
    _keep_state(folder, state)
    parts.save(folder, data)
    return report


def turnaround_sides(sheet_folder, log=print) -> Path | None:
    """turnaround_sides.png: the turnaround with the limbs that carry one-sided parts put together from the part
    layers. klein draws both legs alike, so the drawn turnaround and the parts disagree on an asymmetric outfit;
    here the arms or legs of the turnaround (every pixel nearer to them than to the trunk, as far as no other
    part's cloth lies there - a skirt's hem stays the turnaround's) are replaced by the bare template limb with
    the limb's parts on it. Rules only. Returns the picture's path, or None when no part is one-sided (an older
    picture is then removed)."""
    from scipy import ndimage

    folder = Path(sheet_folder)
    path = folder / "turnaround_sides.png"
    data = parts.load(folder)
    state = _state(folder)
    worn = [part for part in data["parts"] if part.get("on_body") and part.get("use", True)]

    def pair_of(part: dict) -> str | None:
        by = state.get("parts", {}).get(part["id"], {}).get("fit", {}).get("side", {}).get("by")
        return by if by in ("arm", "leg") else _limb_of(part)

    pairs = {pair_of(part) for part in worn if part.get("side") in ("left", "right")} - {None}
    if not pairs or not (folder / "turnaround.png").is_file():
        path.unlink(missing_ok=True)
        return None
    found = body_map(folder)
    template, cells = template3(folder)
    out = Image.open(folder / "turnaround.png").convert("RGB")
    for view, (x0, x1) in cells.items():
        labels = found["labels"][view]
        distance, nearest = ndimage.distance_transform_edt(labels == 0, return_indices=True)
        near = labels[nearest[0], nearest[1]]
        wanted = [1 + LIMBS.index(f"{side}_{pair}") for pair in pairs for side in ("left", "right")]
        region = np.isin(near, wanted) & (distance <= 60)
        base = template.crop((x0, 0, x1, template.height)).convert("RGBA")
        for part in sorted(worn, key=lambda item: item.get("layer", 4)):
            file = folder / "parts" / part["folder"] / f"layer_{view}.png"
            if not file.is_file():
                continue
            layer = Image.open(file).convert("RGBA")
            if pair_of(part) in pairs and (part.get("side") in ("left", "right") or part.get("kind") in ("legwear", "footwear", "gloves")):
                if not (view == "left" and part.get("side") == "right"):
                    base.alpha_composite(layer)
            else:
                # another part's cloth (a dress's hem over the thighs): there the turnaround stays as drawn
                region &= ~ndimage.binary_dilation(np.asarray(layer.getchannel("A")) > 128, iterations=2)
        region = ndimage.binary_opening(region, iterations=2)
        cell = np.asarray(out.crop((x0, 0, x1, out.height))).copy()
        cell[region] = np.asarray(base.convert("RGB"))[region]
        out.paste(Image.fromarray(cell), (x0, 0))
    out.save(path)
    log(f"좌우가 다른 파츠를 넣은 삼면도: {path}")
    return path


# ---- a ready-made sheet with the character on it: plan, turnaround, shared cloth ---------------------------------

def colour_name(rgb) -> str:
    """The plain English colour word for an RGB colour ("dark grey", "blue", "teal") - for the words of a part whose
    picture is all there is to go by."""
    hue, saturation, value = _hsv(rgb)
    if value <= 0.25 or (saturation <= 0.25 and value <= 0.36):
        return "black"
    if saturation <= 0.14:
        return "white" if value >= 0.82 else "dark grey" if value < 0.5 else "grey"
    if hue < 16 or hue >= 338:
        return "pink" if saturation < 0.5 and value > 0.7 else "red"
    if hue < 42:
        return "brown" if value < 0.62 else "beige" if saturation < 0.4 else "orange"
    if hue < 70:
        return "beige" if saturation < 0.3 else "yellow"
    if hue < 150:
        return "green"
    if hue < 200:
        return "teal"
    if hue < 255:
        return "navy blue" if value < 0.42 else "light blue" if saturation < 0.35 and value > 0.75 else "blue"
    if hue < 295:
        return "purple"
    return "pink" if value > 0.7 and saturation < 0.6 else "magenta"


def plan_from_sheet(sheet_folder, log=print) -> Path:
    """parts\\parts.json of a sheet that was read -> parts_plan.json (kept when there is one): the same list an
    illustration gets, so a ready-made sheet's parts can be given better words and "side", "length", "colour" too.
    The words are the garment noun of the part's folder name with the main colour of its own picture in front
    (the names on the sheet may be in any language); they are what the turnaround is drawn from."""
    folder = Path(sheet_folder)
    path = folder / PLAN_FILE
    if path.is_file():
        return path
    data = parts.load(folder)
    out = []
    for part in data["parts"]:
        noun = _sheet_noun({"folder": part.get("folder", "")})
        home = folder / "parts" / part["folder"]
        colour = ""
        for view in ("front", "side", "back"):
            file = home / part.get("views", {}).get(view, {}).get("file", "")
            if view in part.get("views", {}) and file.is_file():
                picture = np.asarray(Image.open(file).convert("RGBA"))
                if (picture[..., 3] < 128).mean() < 0.02:           # no transparency: the paper is white
                    picture = picture.copy()
                    picture[picture[..., :3].min(axis=2) > 238, 3] = 0
                lab = main_colour({"front": picture})
                colour = colour_name(klein.lab_to_rgb(lab)) if lab is not None else ""
                break
        wearable = part.get("kind") not in NOT_ON_BODY and part.get("place") not in ("head", "face", "held")
        notes = [str(note.get("text", note)) if isinstance(note, dict) else str(note) for note in part.get("notes", [])]
        out.append({"id": part["id"], "kind": part.get("kind", "other"), "words": f"{colour} {noun}".strip(), "short": noun,
                    "name_ko": part.get("name_ko") or part.get("name") or noun, "name": part.get("name", ""), **part_keys(part),
                    "build": bool(wearable), "use": bool(part.get("use", True)), "check": False, "notes": notes,
                    "slug": str(part.get("folder", "")).split("_", 1)[-1]})
    reference = folder / "parts" / "reference.png"
    path = write_plan(folder, {"parts": out, "title": data.get("title", ""), "source": "sheet"}, reference if reference.is_file() else None)
    log(f"파츠 목록 (분해도에서): {path}")
    return path


def settle_sheet(sheet_folder, log=print) -> dict:
    """The cut-only half of settle_leaks for layers dressed from a sheet's pictures beside the turnaround: where two
    parts' layers show the same colour at the same place, the cloth is taken out of the layer of the part that does
    not own it (or filled with that part's colour when the owner is worn over it). Nothing is drawn again; the
    sheet's own part pictures are not touched. Returns {part id: {"removed": {view: share}, "filled": {view: share}}}."""
    folder = Path(sheet_folder)
    template, cells = template3(folder)
    bases = {view: template.crop((x0, 0, x1, template.height)) for view, (x0, x1) in cells.items()}
    data = parts.load(folder)
    state = _state(folder)
    plan_parts = {item["id"]: item for item in read_plan(folder)["parts"]} if (folder / PLAN_FILE).is_file() else {}
    entries = {part["id"]: part for part in data["parts"] if part.get("on_body") and part.get("use", True)
               and all((folder / "parts" / part["folder"] / f"layer_{view}.png").is_file() for view in VIEWS)}
    layers = {}
    for part, entry in entries.items():
        home = folder / "parts" / entry["folder"]
        layers[part] = {}
        for view in VIEWS:
            layers[part][view] = clean_view(view, Image.open(_layer_file(home, view)).convert("RGBA"), layers[part].get("front"), None, bases, "")[0]
    kinds = {part: entry.get("kind", "") for part, entry in entries.items()}
    rank = {part: int(plan_parts.get(part, {}).get("layer") or LAYER_RULES.get(kinds[part], LAYER_RULES["other"])[0]) for part in entries}
    found = leaks(layers, kinds, _apart(plan_parts.values()))
    names = {"front": "정면", "left": "측면", "back": "후면"}
    report = {}
    for part, entry in entries.items():
        removed, filled = {}, {}
        for view, items in found.get(part, {}).items():
            total = max(int((np.asarray(layers[part][view].getchannel("A")) > 128).sum()), 1)
            cut = mended = 0
            for item in items:
                layers[part][view], gone, inside = _cut_or_fill(layers[part][view], item["mask"], rank[part] < rank.get(item["owner"], 0))
                cut, mended = cut + gone, mended + inside
            if cut:
                removed[view] = round(cut / total, 3)
            if mended:
                filled[view] = round(mended / total, 3)
        record = state["parts"].setdefault(part, {})
        record["notes"] = [note for note in record.get("notes", []) if not note.startswith("다른 파츠(")]
        if removed or filled:
            home = folder / "parts" / entry["folder"]
            for view in VIEWS:
                layers[part][view].save(home / f"layer_{view}.png")
                (home / f"full_{view}.png").unlink(missing_ok=True)
            owners = sorted({item["owner"] for items in found[part].values() for item in items})
            note = f"다른 파츠({', '.join(owners)})가 같이 그려진 부분: "
            if removed:
                note += "잘라냄 " + ", ".join(f"{names[view]} {value:.0%}" for view, value in removed.items()) + ". "
            if filled:
                note += "그 파츠 밑에 깔리는 자리는 이 파츠의 색으로 메움 (추정) " + ", ".join(f"{names[view]} {value:.0%}" for view, value in filled.items()) + "."
            record["notes"].append(note.strip())
            log(f"파츠 {part} {entry.get('name_ko', '')}: {note.strip()}")
        record["leak"] = {"removed": removed, "filled": filled}
        report[part] = record["leak"]
    _keep_state(folder, state)
    return report
