r"""The parts of an outfit, each alone, before any three-view sheet is drawn ("outfit breakdown", 衣装分解図).

An illustration shows an outfit once, worn, from one side. Before a three-view sheet (sheet.py) can be made
from it, the outfit is taken apart: every part (bolero, swimsuit, socks ...) gets pictures of itself ALONE,
from the front, and from the back and the side as far as they can be seen or guessed. What was guessed is
marked, because a person has to look at exactly those pictures. This module holds

  * the format both makers of such pictures share (the local generator, and a ready-made breakdown sheet
    picture from any outside tool),
  * `read_sheet`: a breakdown sheet picture -> that format,
  * `compose`: that format -> a breakdown sheet picture (breakdown.png) a person can check at a glance.

THE FORMAT

    <sheet folder>\parts\parts.json
    <sheet folder>\parts\reference.png            the character illustration, when known
    <sheet folder>\parts\NN_slug\front.png        RGBA, the part alone on a transparent background, trimmed
                          \back.png, side.png ... with a small margin
    <sheet folder>\parts\parts_check.jpg          what was read, drawn over the picture it was read from
    <sheet folder>\breakdown.png                  the composed sheet

    parts.json
    {"version": 1,
     "title": "...",                              as written on the sheet, or given by the generator
     "source": {"kind": "sheet" | "illustration", "file": "..."},
     "parts": [
       {"id": "01", "folder": "01_bolero",
        "name": "...",                            as written on the sheet or given by the generator
        "name_ko": "...",                         for the user; the name itself when it cannot be translated
        "kind": "top",                            one of KINDS
        "views": {"front": {"file": "front.png", "guessed": false, "count": 1, "caption": "正面"},
                  "back": {...}, "side": {...}},
        "notes": [{"text": "...", "guessed": true}],
        "use": true}]}

    View names: front, back, side (the outer side), and "other" for a caption that names no such side
    (a detail, the inside). A second picture of the same side is "side_2". A part whose pictures have no
    view caption has them all as "front". `count` is how many separate objects one picture shows (2 for a
    pair of socks). `guessed` on a view: the whole picture was not seen in the illustration; on a note: the
    note says what was guessed.

    Additions to the decided format, all optional (a reader must not need them), each with its reason:
      "reference"     "reference.png" when the illustration was found on the sheet and saved beside parts.json.
      "notes"         [{"text", "guessed", "where": "header" | "footer"}]: what the sheet says about itself
                      outside all panels (a series name beside the title, "sizes are relative to the length of
                      01" in the footer). The sentence that explains the red print is the sheet's legend and
                      is left out; `compose` writes its own. The footer remark about sizes is exactly what
                      the body-dressing step needs to know how far "scale" can be trusted, so it is kept.
      "scale_basis"   "sheet": the scales are the proportions the author of a sheet drew (written by
                      `read_sheet`; whether the author kept true proportions is at best said in "notes");
                      absent: nobody has said what the scales mean (the generator writes 1.0 for all).
      part "place"    head | face | neck | torso | hips | hands | legs | feet | held | unknown. Where the
                      part sits on the body, from its kind and name: the step that dresses the body template
                      has to know where to put a picture that shows the part alone. `load` fills it in
                      for files that lack it.
      part "refs"     ids of other parts its notes name ("06に取り付け": worn on part 06). A frill has no
                      place of its own; it sits where the part it is fastened to sits. `load` gives [] when absent.
      part "scale"    pixels of this part's pictures per unit of length shared by all parts that have a
                      scale. Parts with a scale are drawn in the same proportion to each other by `compose`
                      (a sheet that was read keeps the sizes its author chose); parts without one are drawn
                      as large as their kind usually is.
      view "box"      [x0, y0, x1, y1] of the picture in the source file, to find it again.
      view "size"     [width, height] of the picture file.
      view "objects"  [[x0, y0, x1, y1], ...] when count > 1: where each object lies in the picture FILE, left
                      to right. The next step need not segment a pair again. (Dropped when a sheet of ours
                      is read back through its embedded text: the picture file is another one then.)
      view "holes"    "kept" | "open", only when the picture encloses paper-white areas wide enough to be
                      openings: "open" = they were made transparent (a ring, an open back); "kept" = they
                      are most of the picture, which is then a line drawing of something white, and they
                      stayed opaque. `read_sheet(holes={id: ...})` / "parts-from --fill / --open" overrule it.
      note "view"     the view a note belongs to: it stood beside that view's caption, or it is what the
                      caption said beyond the side ("外側面・ヒールの高さは推定" -> side, guessed, and the
                      note "ヒールの高さは推定").
      "reading"       how a sheet was read: {"ocr": [languages] or [], "embedded": bool, "warnings": [...]}.
                      Every warning names something a person should look at in parts_check.jpg.

    "side" is the OUTER side of the part and has no left or right: the three-view step uses it for the
    left side and mirrors it for the right (a part that differs left and right needs "side" and "side_2"
    with notes saying which is which).

    What `load` insists on (a hand-edited file gets a sentence, not a traceback): UTF-8 (a BOM is fine), ids
    unique (a number is taken as "01"), "folder" and "file" plain names inside the parts folder, "kind" one of
    KINDS, view names front|back|side|other(_N), "use" true/false, "scale" a positive number or absent.

READING A SHEET OF OUR OWN

    `compose` stores the content and the exact layout in the PNG (text chunk CHUNK_KEY) with a checksum of the
    picture. `read_sheet` uses it only when the checksum still fits (an edited, flipped or re-saved picture
    is read by looking), takes no path from it (folder and file names are made anew from id, name and view)
    and decodes every mask before it touches the folder. The pictures that come back are as large as they
    were drawn on that sheet; composing such a folder again gives the same sheet. Parts with "use": false
    travel as content without pictures and get their pictures back only from the folder being read into.
    An existing parts folder is never overwritten: it is moved to parts_old_<date>_<time> beside it.
"""
from __future__ import annotations

import base64
import io
import json
import re
import shutil
import struct
import unicodedata
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from . import ocr_win

VERSION = 1
KINDS = ("top", "bodysuit", "dress", "bottom", "skirt", "legwear", "footwear", "gloves", "neckwear", "frill",
         "hair", "headwear", "eyewear", "accessory", "prop", "other")
VIEWS = ("front", "back", "side", "other")
PLACES = {"top": "torso", "bodysuit": "torso", "dress": "torso", "bottom": "hips", "skirt": "hips", "legwear": "legs",
          "footwear": "feet", "gloves": "hands", "neckwear": "neck", "frill": "unknown", "hair": "head", "headwear": "head",
          "eyewear": "face", "accessory": "unknown", "prop": "held", "other": "unknown"}
CHUNK_KEY = "kk2vrc:parts"      # the PNG text chunk a composed sheet carries its own content in

# ---------------------------------------------------------------------------------------------------------
# Words. Everything is matched on text made plain by `_plain` (width, case and voiced marks folded: OCR
# confuses ボ and ポ on small print).

# (keywords, kind, Korean, slug for the folder name, place or None). The LAST keyword found in a name decides:
# in Japanese, Korean and English alike the thing itself stands at the end ("リボン付きの小道具" is a prop).
_PART_WORDS = [
    (("髪飾り", "髪留め", "ヘアピン", "ヘアクリップ", "hair ornament", "hairpin", "hair clip", "머리 장식", "머리장식", "헤어핀", "머리핀"), "accessory", "머리 장식", "hair_ornament", "head"),
    (("ヘアリボン", "hair ribbon", "hair bow", "헤어 리본", "헤어리본", "머리 리본"), "accessory", "헤어 리본", "hair_ribbon", "head"),
    (("ウィッグ", "かつら", "wig", "가발"), "hair", "가발", "wig", None),
    (("三つ編み", "ツインテール", "ポニーテール", "braid", "twintail", "ponytail", "땋은 머리", "트윈테일", "포니테일"), "hair", "땋은 머리", "hair", None),
    (("ヘイロー", "ハロー", "天使の輪", "光輪", "halo", "헤일로", "광륜", "천사 고리"), "headwear", "헤일로", "halo", None),
    (("眼鏡", "メガネ", "めがね", "サングラス", "ゴーグル", "glasses", "sunglasses", "goggles", "안경", "선글라스", "고글"), "eyewear", "안경", "glasses", None),
    (("水着", "スイムスーツ", "swimsuit", "swimwear", "수영복"), "bodysuit", "수영복", "swimsuit", None),
    (("レオタード", "ボディスーツ", "バニースーツ", "leotard", "bodysuit", "레오타드", "바디슈트", "보디슈트"), "bodysuit", "레오타드", "leotard", None),
    (("ボレロ", "bolero", "볼레로"), "top", "볼레로", "bolero", None),
    (("ジャケット", "ブレザー", "jacket", "blazer", "재킷", "자켓", "블레이저"), "top", "재킷", "jacket", None),
    (("コート", "coat", "코트"), "top", "코트", "coat", None),
    (("カーディガン", "cardigan", "가디건", "카디건"), "top", "가디건", "cardigan", None),
    (("パーカー", "フーディ", "hoodie", "parka", "후드", "후디"), "top", "후드", "hoodie", None),
    (("セーター", "ニット", "sweater", "스웨터", "니트"), "top", "스웨터", "sweater", None),
    (("ブラウス", "blouse", "블라우스"), "top", "블라우스", "blouse", None),
    (("シャツ", "shirt", "셔츠"), "top", "셔츠", "shirt", None),
    (("ベスト", "vest", "조끼", "베스트"), "top", "조끼", "vest", None),
    (("ケープ", "マント", "cape", "cloak", "케이프", "망토"), "top", "망토", "cape", None),
    (("トップス", "上着", "top", "tops", "상의", "윗옷"), "top", "상의", "top", None),
    (("ワンピース", "ドレス", "dress", "one-piece", "원피스", "드레스"), "dress", "원피스", "dress", None),
    (("スカート", "skirt", "스커트", "치마"), "skirt", "스커트", "skirt", None),
    (("ショートパンツ", "ホットパンツ", "ブルマ", "shorts", "반바지", "쇼츠", "핫팬츠"), "bottom", "반바지", "shorts", None),
    (("パンツ", "ズボン", "pants", "trousers", "바지", "팬츠"), "bottom", "바지", "pants", None),
    (("フリル", "レース", "frill", "ruffle", "lace", "프릴", "레이스"), "frill", "프릴", "frill", None),
    (("スカーフ", "scarf", "스카프"), "neckwear", "스카프", "scarf", None),
    (("ネクタイ", "necktie", "tie", "넥타이"), "neckwear", "넥타이", "necktie", None),
    (("チョーカー", "choker", "초커"), "neckwear", "초커", "choker", None),
    (("マフラー", "muffler", "머플러", "목도리"), "neckwear", "목도리", "muffler", None),
    (("ネックレス", "necklace", "목걸이"), "neckwear", "목걸이", "necklace", None),
    (("襟", "カラー", "collar", "칼라", "옷깃"), "neckwear", "칼라", "collar", None),
    (("グローブ", "手袋", "gloves", "glove", "장갑", "글러브"), "gloves", "장갑", "gloves", None),
    (("アームカバー", "袖", "sleeves", "sleeve", "arm cover", "소매", "암 커버"), "gloves", "소매", "sleeves", None),
    (("ソックス", "靴下", "socks", "sock", "양말", "삭스"), "legwear", "양말", "socks", None),
    (("ニーハイ", "サイハイ", "thighhighs", "thigh highs", "knee highs", "니삭스", "니하이", "사이하이"), "legwear", "니삭스", "socks", None),
    (("ストッキング", "タイツ", "stockings", "tights", "pantyhose", "스타킹", "타이츠"), "legwear", "스타킹", "stockings", None),
    (("ガーター", "garter", "가터"), "legwear", "가터", "garter", None),
    (("ブーツ", "boots", "boot", "부츠"), "footwear", "부츠", "boots", None),
    (("靴", "シューズ", "パンプス", "サンダル", "ローファー", "スニーカー", "ヒール", "shoes", "shoe", "pumps", "sandals", "heels", "sneakers", "신발", "구두", "샌들", "힐", "운동화"), "footwear", "신발", "shoes", None),
    (("帽子", "キャップ", "ハット", "ベレー", "hat", "cap", "beret", "모자", "베레모"), "headwear", "모자", "hat", None),
    (("カチューシャ", "ヘッドドレス", "ティアラ", "王冠", "headband", "headdress", "tiara", "crown", "머리띠", "헤드드레스", "티아라", "왕관"), "headwear", "머리띠", "headband", None),
    (("リボン", "ribbon", "bow", "리본"), "accessory", "리본", "ribbon", None),
    (("ベルト", "belt", "벨트"), "accessory", "벨트", "belt", "hips"),
    (("イヤリング", "ピアス", "earring", "earrings", "귀걸이"), "accessory", "귀걸이", "earrings", "head"),
    (("ブレスレット", "腕輪", "bracelet", "팔찌"), "accessory", "팔찌", "bracelet", "hands"),
    (("バッグ", "鞄", "かばん", "ポーチ", "bag", "pouch", "가방", "파우치"), "accessory", "가방", "bag", None),
    (("アクセサリー", "飾り", "accessory", "ornament", "액세서리", "장식"), "accessory", "장식", "accessory", None),
    (("小道具", "杖", "ステッキ", "剣", "武器", "銃", "鞭", "prop", "staff", "wand", "sword", "weapon", "whip", "소품", "소도구", "지팡이", "무기", "채찍"), "prop", "소품", "prop", None),
    (("髪", "ヘア", "hair", "머리", "헤어"), "hair", "머리", "hair", None),
]
# Words that only describe; with them a whole Japanese name can be put into Korean word by word.
_DESCRIBING = {"セーラーカラー": "세일러 칼라", "セーラー": "세일러", "黒": "검은", "白": "흰", "赤": "빨간", "青": "파란", "緑": "초록", "紺": "남색",
               "ワンピース": "원피스", "二段": "2단", "ニ段": "2단", "三段": "3단", "星形": "별 모양", "星型": "별 모양", "留め具": "고정구", "ハーフ": "하프",
               "ニーハイ": "니하이", "サイハイ": "사이하이", "ショート": "쇼트", "ロング": "롱", "ミニ": "미니", "三つ編み": "땋은 머리", "ひし形": "마름모",
               "菱形": "마름모", "ヘア": "헤어", "アンダーリム": "언더림", "付き": "달린", "小": "작은", "大": "큰", "左": "왼쪽", "右": "오른쪽",
               "フリル": "프릴", "リボン": "리본", "レース": "레이스", "の": "", "・": "·", "と": "\0"}

_VIEW_WORDS = [  # longest first within the whole list (sorted below)
    ("side", ("外側面", "左側面", "右側面", "側面", "サイド", "横", "측면", "옆면", "옆모습", "옆", "외측면", "바깥쪽", "side", "left", "right", "profile")),
    ("front", ("正面", "前面", "フロント", "前", "정면", "전면", "앞면", "앞모습", "앞", "front")),
    ("back", ("背面", "後面", "裏面", "後ろ", "バック", "後", "裏", "후면", "배면", "뒷면", "뒷모습", "뒤", "back", "rear", "behind")),
    ("other", ("内側面", "上面", "下面", "底面", "内側", "斜め", "拡大", "詳細", "展開", "その他", "윗면", "아랫면", "밑면", "안쪽", "확대", "상세", "기타",
               "top", "bottom", "inside", "detail", "closeup", "close-up", "other")),
]
_GUESS_WORDS = ("推定", "想定", "推測", "予想", "추정", "주정", "상정", "예상", "추측", "guessed", "guess", "estimated", "assumed", "inferred", "imagined")
_VIEW_TAILS = ("図", "ビュー", "view", "side", "모습", "도")       # may follow a view word and still be a caption
CAPTIONS = {"ko": {"front": "정면", "back": "후면", "side": "측면", "other": "기타", "guess": "(추정)"},
            "ja": {"front": "正面", "back": "背面", "side": "側面", "other": "その他", "guess": "（推定）"},
            "en": {"front": "front", "back": "back", "side": "side", "other": "other", "guess": " (guess)"}}
SHEET_WORDS = {"ko": {"sheet": "의상 분해도", "footer": "빨간 글씨는 원화에 보이지 않아 추정한 부분입니다.", "sizes": "파츠끼리의 크기 비율은 원본 그대로입니다."},
               "ja": {"sheet": "衣装分解図", "footer": "赤字は原画から推定した箇所を示します。", "sizes": "各パーツの大きさの比率は元のままです。"},
               "en": {"sheet": "outfit breakdown", "footer": "Red marks what was guessed from the illustration.", "sizes": "The parts keep their relative sizes."}}


def _plain(text: str) -> str:
    """Text as it is compared: full width folded, lower case, voiced marks (゛゜) dropped."""
    folded = unicodedata.normalize("NFKC", text).lower()
    kana = "".join(c for c in unicodedata.normalize("NFD", folded) if c not in "\u3099\u309a")
    return unicodedata.normalize("NFC", kana) if not re.search("[\uac00-\ud7a3]", folded) else folded


def _is_wordy(char: str) -> bool:
    return char.isascii() and char.isalnum()


def _find_word(plain_text: str, word: str, start: int = 0) -> int:
    """Where a keyword stands in a text; Latin words only as whole words ("bow" is not in "elbow")."""
    key = _plain(word)
    at = plain_text.find(key, start)
    while at >= 0:
        before = plain_text[at - 1] if at else " "
        after = plain_text[at + len(key)] if at + len(key) < len(plain_text) else " "
        if not (_is_wordy(key[0]) and _is_wordy(before)) and not (_is_wordy(key[-1]) and _is_wordy(after)):
            return at
        at = plain_text.find(key, at + 1)
    return -1


def classify_name(name: str) -> dict:
    """kind, Korean name, folder slug and place of a part from what it is called."""
    plain = _plain(name)
    if " with " in plain:                      # "prop with a ribbon": the thing stands before "with"
        plain = plain.split(" with ")[0]
    best = None
    for words, kind, korean, slug, place in _PART_WORDS:
        for word in words:
            at = _find_word(plain, word)
            if at >= 0:
                rank = (at + len(_plain(word)), len(word))
                if best is None or rank > best[0]:
                    best = (rank, kind, korean, slug, place)
    if best is None:
        return {"kind": "other", "name_ko": name, "slug": "part", "place": "unknown"}
    _, kind, korean, slug, place = best
    whole = name if re.search("[\uac00-\ud7a3]", name) else _to_korean(name)
    return {"kind": kind, "name_ko": whole or korean, "slug": slug, "place": place or PLACES[kind]}


def _to_korean(name: str) -> str | None:
    """A Japanese name put into Korean word by word, or None when a word is not known."""
    lexicon = {_plain(k): v for k, v in _DESCRIBING.items()}
    for words, _, korean, _, _ in _PART_WORDS:
        for word in words:
            if re.search("[\u3040-\u30ff\u4e00-\u9fff]", word):
                lexicon.setdefault(_plain(word), korean)
    keys = sorted(lexicon, key=len, reverse=True)
    plain, out, at = _plain(name).replace(" ", ""), [], 0
    if not re.search("[\u3040-\u30ff\u4e00-\u9fff]", plain):
        return None
    while at < len(plain):
        for key in keys:
            if plain.startswith(key, at):
                out.append(lexicon[key])
                at += len(key)
                break
        else:
            return None
    words = []
    for word in out:
        if word == "\0" and words:             # と: 와 after a vowel, 과 after a final consonant
            last = words[-1][-1]
            words[-1] += "과" if "\uac00" <= last <= "\ud7a3" and (ord(last) - 0xac00) % 28 else "와"
        elif word and word != "\0":
            words.append(word)
    return " ".join(words) or None


def _view_of(text: str) -> tuple[str | None, str]:
    """(view, the rest) when a text starts with a view word and goes on like a caption, else (None, text).

    "背面（推定）" and "外側面・ヒールの高さは推定" are captions; "背面は推定" is a sentence about the back, a note.
    """
    plain = _plain(text).replace(" ", "").lstrip("([<・·-:")
    pairs = sorted(((_plain(word), view) for view, words in _VIEW_WORDS for word in words), key=lambda p: -len(p[0]))
    for word, view in pairs:
        if plain.startswith(word):
            rest = plain[len(word):]
            for tail in _VIEW_TAILS:
                if rest.startswith(tail):
                    rest = rest[len(tail):]
                    break
            if not rest or rest[0] in "()[]<>・·,/:;-–—、。.~":
                if len(word) == 1 and rest.strip("()[]<>・·,/:;-–—、。.~") and not _has_guess(rest):
                    continue                    # one character is too little to call a longer text a caption
                return view, rest
    return None, plain


def _has_guess(text: str) -> bool:
    plain = _plain(text)
    return any(_find_word(plain, word) >= 0 for word in _GUESS_WORDS)


def _only_guess(text: str) -> bool:
    """A text that is nothing but the mark itself: "（推定）", "(추정)"."""
    plain = re.sub(r"[\s()\[\]<>・·,.:;~\-]", "", _plain(text))
    return plain in {_plain(word) for word in _GUESS_WORDS}


# ---------------------------------------------------------------------------------------------------------
# The parts folder


def parts_folder(sheet_folder) -> Path:
    return Path(sheet_folder) / "parts"


_VIEW_KEY = re.compile(r"^(front|back|side|other)(_[0-9]{1,2})?$")


def _one_name(text) -> bool:
    """Whether a text is one plain file or folder name (nothing that leads out of the parts folder)."""
    return isinstance(text, str) and bool(text.strip()) and text not in (".", "..") and not any(c in text for c in '/\\:*?"<>|')


def load(sheet_folder) -> dict:
    """parts.json of a sheet folder, checked far enough that the rest can rely on it.

    The file is meant to be corrected by hand, so every slip a hand makes gets a sentence that names the
    part and the key (not a traceback): a text where a list belongs, a number as id, a kind that does not
    exist, the same id twice after copying a part. What can be understood is taken as meant (a note written
    as a plain text, an id typed as a number); what is ambiguous ("use": "false") is refused.
    """
    path = parts_folder(sheet_folder) / "parts.json"
    if not path.is_file():
        raise RuntimeError(f"{path} 가 없습니다. 먼저 'kk2vrc_sheet parts-from <분해도 그림> <시트 폴더>' 로 파츠를 읽어 들이세요.")
    try:
        text = path.read_bytes().decode("utf-8-sig")        # Notepad and PowerShell 5 put a BOM in front
    except UnicodeDecodeError:
        raise RuntimeError(f"{path} 가 UTF-8 이 아닙니다. 메모장에서 '다른 이름으로 저장' → 인코딩 'UTF-8' 로 저장하세요.") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"{path} 를 읽을 수 없습니다 (JSON 오류: {error}). 고친 곳의 쉼표·따옴표를 확인하세요.") from None

    def wrong(message):
        return RuntimeError(f"{path}: {message}")

    if not isinstance(data, dict):
        raise wrong("맨 바깥은 { } 여야 합니다 (\"parts\" 목록이 그 안에 있습니다).")
    version = data.get("version", VERSION)
    if isinstance(version, (int, float)) and not isinstance(version, bool) and version > VERSION:
        raise wrong(f"더 새로운 형식(version {version})입니다. 이 프로그램은 version {VERSION} 까지 읽습니다. kk2vrc 를 새 버전으로 바꾸세요.")
    if not isinstance(data.get("parts"), list):
        raise wrong("\"parts\" 목록이 없습니다.")
    data["title"] = str(data.get("title") or "")
    seen: set[str] = set()
    for index, part in enumerate(data["parts"], start=1):
        if not isinstance(part, dict):
            raise wrong(f"{index}번째 파츠가 {{ }} 로 묶인 항목이 아닙니다.")
        for key in ("id", "folder", "views"):
            if key not in part:
                raise wrong(f"파츠에 \"{key}\" 가 없습니다 ({part.get('id', f'{index}번째')}).")
        if isinstance(part["id"], bool) or not isinstance(part["id"], (str, int)):
            raise wrong(f"{index}번째 파츠의 \"id\" 는 \"01\" 같은 글자여야 합니다.")
        part["id"] = f"{part['id']:02d}" if isinstance(part["id"], int) else part["id"].strip()
        number = part["id"]
        if not number:
            raise wrong(f"{index}번째 파츠의 \"id\" 가 비어 있습니다.")
        if number in seen:
            raise wrong(f"\"id\" {number} 이 두 번 나옵니다. 파츠를 복사했다면 id 와 folder 를 새 것으로 바꾸세요.")
        seen.add(number)
        if not _one_name(part["folder"]):
            raise wrong(f"파츠 {number} 의 \"folder\" 는 parts 폴더 안의 폴더 이름 하나여야 합니다 (받은 값: {part['folder']!r}).")
        part["name"] = str(part.get("name") or number)
        part["name_ko"] = str(part.get("name_ko") or part["name"])
        part.setdefault("kind", "other")
        if part["kind"] not in KINDS:
            raise wrong(f"파츠 {number} 의 \"kind\" \"{part['kind']}\" 는 쓸 수 없습니다. {' / '.join(KINDS)} 중 하나로 고치세요.")
        if not isinstance(part.setdefault("use", True), bool):
            raise wrong(f"파츠 {number} 의 \"use\" 는 따옴표 없는 true 또는 false 여야 합니다 (받은 값: {part['use']!r}).")
        scale = part.get("scale")
        if scale is not None and (isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale <= 0):
            raise wrong(f"파츠 {number} 의 \"scale\" 은 0보다 큰 숫자여야 합니다 (받은 값: {scale!r}). 모르면 그 줄을 지우세요.")
        if not isinstance(part["views"], dict):
            raise wrong(f"파츠 {number} 의 \"views\" 는 {{\"front\": {{\"file\": \"front.png\"}}}} 꼴이어야 합니다.")
        for name, view in part["views"].items():
            if not _VIEW_KEY.match(name):
                hint = " 왼쪽·오른쪽 옆모습은 \"side\" (바깥쪽 옆면) 하나로 적습니다." if name in ("left", "right") else ""
                raise wrong(f"파츠 {number} 의 방향 이름 \"{name}\" 은 쓸 수 없습니다. front / back / side / other (같은 방향이 더 있으면 front_2 …) 중 하나여야 합니다.{hint}")
            if isinstance(view, str):       # "back": "back.png"
                view = part["views"][name] = {"file": view}
            if not isinstance(view, dict) or not _one_name(view.get("file")):
                raise wrong(f"파츠 {number} 의 {name} 은 {{\"file\": \"{name}.png\"}} 꼴이어야 합니다 (그림 파일 이름 하나).")
            view["guessed"] = view.get("guessed", False) is True
            count = view.get("count", 1)
            view["count"] = count if isinstance(count, int) and not isinstance(count, bool) and count >= 1 else 1
            view["caption"] = str(view.get("caption") or "")
        notes = part.get("notes") or []
        if isinstance(notes, str):
            notes = [notes]
        if not isinstance(notes, list):
            raise wrong(f"파츠 {number} 의 \"notes\" 는 [ ] 목록이어야 합니다.")
        part["notes"] = []
        for note in notes:
            if isinstance(note, str):       # a plain text is a note; red when it says it is a guess
                note = {"text": note, "guessed": _has_guess(note)}
            if not isinstance(note, dict) or not isinstance(note.get("text", ""), str):
                raise wrong(f"파츠 {number} 의 메모는 {{\"text\": \"...\", \"guessed\": false}} 꼴이어야 합니다.")
            note["text"] = note.get("text", "")
            note["guessed"] = note.get("guessed", False) is True
            part["notes"].append(note)
        # Where on the body the part sits and which parts it hangs on: every consumer finds the keys,
        # whoever wrote the file.
        if not isinstance(part.get("place"), str):
            known = classify_name(part["name"])["place"]
            part["place"] = known if known != "unknown" else PLACES.get(part["kind"], "unknown")
        if not isinstance(part.get("refs"), list):
            part["refs"] = []
    sheet_notes = data.get("notes")
    if sheet_notes is not None:
        if isinstance(sheet_notes, str):
            sheet_notes = [sheet_notes]
        if not isinstance(sheet_notes, list):
            raise wrong("맨 위의 \"notes\" 는 [ ] 목록이어야 합니다.")
        data["notes"] = []
        for note in sheet_notes:
            if isinstance(note, str):
                note = {"text": note}
            if not isinstance(note, dict) or not isinstance(note.get("text", ""), str):
                raise wrong("맨 위의 메모는 {\"text\": \"...\", \"where\": \"footer\"} 꼴이어야 합니다.")
            data["notes"].append({**note, "text": note.get("text", ""), "guessed": note.get("guessed", False) is True,
                                  "where": note.get("where") if note.get("where") in ("header", "footer") else "footer"})
    return data


def save(sheet_folder, data: dict) -> Path:
    path = parts_folder(sheet_folder) / "parts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def _fresh(sheet_folder, log) -> tuple[Path, Path | None]:
    """An empty parts folder. -> (the folder, where what was there before has gone, or None)

    Reading a sheet writes parts.json and every picture anew. What was there (parts switched off with
    "use": false, names and kinds corrected by hand, pictures retouched) would be lost without a word, so an
    existing parts folder is moved aside whole, never deleted.
    """
    import time

    folder = parts_folder(sheet_folder)
    kept = None
    if folder.is_dir() and any(folder.iterdir()):
        kept = folder.with_name(f"parts_old_{time.strftime('%Y%m%d_%H%M%S')}")
        number = 1
        while kept.exists():
            number += 1
            kept = folder.with_name(f"parts_old_{time.strftime('%Y%m%d_%H%M%S')}_{number}")
        try:
            folder.rename(kept)
        except OSError as error:
            raise RuntimeError(f"이전 파츠 폴더를 옮기지 못했습니다 ({folder} -> {kept.name}: {error}). "
                               "그 폴더의 그림을 다른 프로그램에서 열어 두었다면 닫고 다시 해 보세요.") from None
        log(f"  이전 파츠 폴더는 지우지 않고 {kept.name} 으로 옮겼습니다 (손으로 고친 parts.json 과 그림이 그대로 있습니다).")
    folder.mkdir(parents=True, exist_ok=True)
    return folder, kept


def _view_name(view: str, taken) -> str:
    """front, then front_2, front_3: a part can have two pictures of the same side."""
    name, number = view, 1
    while name in taken:
        number += 1
        name = f"{view}_{number}"
    return name


# ---------------------------------------------------------------------------------------------------------
# Reading a sheet picture: where things are


def _background(rgb: np.ndarray) -> np.ndarray:
    """The paper colour: the lightest of the big flat colours (an illustration may bring a big dark one)."""
    small = rgb[::2, ::2].reshape(-1, 3)
    code = (small[:, 0].astype(np.int32) >> 3 << 10) | (small[:, 1].astype(np.int32) >> 3 << 5) | (small[:, 2].astype(np.int32) >> 3)
    counts = np.bincount(code, minlength=32768)
    big = np.nonzero(counts >= 0.35 * counts.max())[0]
    light = [(((c >> 10) & 31) * 0.30 + ((c >> 5) & 31) * 0.59 + (c & 31) * 0.11, c) for c in big]
    best = max(light)[1]
    centre = np.median(small[code == best], axis=0)
    near = small[np.abs(small.astype(np.int16) - centre).max(axis=1) <= 6]
    return np.median(near, axis=0).astype(np.float32)


def _difference(rgb: np.ndarray, background: np.ndarray) -> np.ndarray:
    """How far each pixel is from the paper colour (largest channel difference, 0..255)."""
    return np.abs(rgb.astype(np.float32) - background).max(axis=2)


def _side_block(paper: np.ndarray) -> tuple[int, int]:
    """What stands at the left edge and is not paper from top to bottom. -> (margin, block)

    `paper` is True where a pixel has the paper colour. `margin` is the run of columns without paper right
    at the edge (the dark surround of a screenshot, a frame, or an illustration on a dark backdrop).
    `block` goes on to the last such run in the left 60 %: an illustration on its own backdrop either has no
    paper at all or is framed by its backdrop (a light picture on a mat), and both end with a full-height
    run of columns without paper. Columns of the sheet always show paper somewhere.
    """
    height, width = paper.shape
    share = paper.mean(axis=0)
    bare = ndimage.median_filter(share, size=5, mode="nearest") < 0.05
    margin = 0
    while margin < width and (bare[margin] or share[margin] < 0.05):
        margin += 1
    if not bare[:3].all():
        return margin, 0
    edge, x = 0, 0
    while x < int(width * 0.6):
        if bare[x]:
            end = x
            while end < width and bare[end]:
                end += 1
            # The far side of a mat is about as wide as the near side; the rule under a title that a frame
            # around the sheet happens to face is not.
            if end - x >= 3 and (x == 0 or end - x >= 0.5 * margin):
                edge = end
            x = end
        else:
            x += 1
    return margin, (edge if edge >= 0.06 * width or edge >= 40 else 0)


def _has_picture(rgb: np.ndarray) -> bool:
    """Whether a block shows something (an illustration) and is not one flat colour (a margin, a frame)."""
    if rgb.size == 0:
        return False
    small = rgb[::2, ::2].reshape(-1, 3).astype(np.int16)
    colour = np.median(small, axis=0)
    return float((np.abs(small - colour).max(axis=1) > 40).mean()) >= 0.02


def _split(rgb: np.ndarray, background: np.ndarray) -> tuple[tuple, tuple | None]:
    """(box of the sheet, box of the illustration or None), boxes as (x0, y0, x1, y1).

    Around the sheet there may be things that are neither: the dark surround of a screenshot, a thick
    frame. Left in, they are one huge blob that ends up inside some part's picture, so every edge is
    trimmed of what has no paper in it. The illustration is the one block that shows a picture; it usually
    stands at an edge, but on a sheet pasted onto a larger white canvas it stands free.
    """
    paper = _difference(rgb, background) <= 10
    height, width = paper.shape
    views = {"left": paper, "right": paper[:, ::-1], "top": paper.T, "bottom": paper.T[:, ::-1]}
    found = {side: _side_block(view) for side, view in views.items()}

    def region(side, size):
        return {"left": (0, 0, size, height), "right": (width - size, 0, width, height),
                "top": (0, 0, width, size), "bottom": (0, height - size, width, height)}[side]

    def relative(side):
        return found[side][1] / (width if side in ("left", "right") else height)

    illustration = None
    for side in sorted(found, key=relative, reverse=True):
        block = found[side][1]
        if block:
            x0, y0, x1, y1 = region(side, block)
            if _has_picture(rgb[y0:y1, x0:x1]):
                illustration = (side, block)
                break
    trim = {side: margin for side, (margin, _) in found.items()}
    gap = 2   # the seam is soft in a JPEG; neither side wants those columns
    if illustration:
        trim[illustration[0]] = illustration[1] + gap
    left, right, top, bottom = trim["left"], trim["right"], trim["top"], trim["bottom"]
    if width - left - right < 32 or height - top - bottom < 32:
        return (0, 0, width, height), None
    sheet = (left, top, width - right, height - bottom)
    box = None
    if illustration:
        x0, y0, x1, y1 = region(*illustration)
        if illustration[0] in ("left", "right"):       # without the surround above and below it
            y0, y1 = top, height - bottom
        else:
            x0, x1 = left, width - right
        box = (x0, y0, x1, y1)
    else:
        # A solid rectangle standing free: most of the sheet's height (or width), filled edge to edge.
        inner = ~paper[sheet[1]:sheet[3], sheet[0]:sheet[2]]
        solid = cv2.morphologyEx(inner.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
        best = None
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            tall, wide = h >= 0.6 * inner.shape[0], w >= 0.6 * inner.shape[1]
            if (tall or wide) and not (tall and wide) and area >= 0.9 * w * h and w * h >= 0.04 * inner.size and \
                    (best is None or area > best[4]) and _has_picture(rgb[sheet[1] + y:sheet[1] + y + h, sheet[0] + x:sheet[0] + x + w]):
                best = (x, y, w, h, area)
        if best is not None:
            x, y, w, h, _ = best
            box = (sheet[0] + x, sheet[1] + y, sheet[0] + x + w, sheet[1] + y + h)
            sides = {"left": (sheet[0], sheet[1], box[0] - gap, sheet[3]), "right": (box[2] + gap, sheet[1], sheet[2], sheet[3]),
                     "top": (sheet[0], sheet[1], sheet[2], box[1] - gap), "bottom": (sheet[0], box[3] + gap, sheet[2], sheet[3])}
            rest = max(sides.values(), key=lambda r: max(r[2] - r[0], 0) * max(r[3] - r[1], 0))
            if rest[2] - rest[0] >= 32 and rest[3] - rest[1] >= 32:
                sheet = rest
            else:
                box = None
    return sheet, box


def _calm(difference: np.ndarray) -> np.ndarray:
    """Paper away from anything drawn: every pixel of the 9x9 around it is within 20 of the paper colour."""
    return cv2.erode((difference <= 20).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0


def _first_noise(difference: np.ndarray) -> float:
    """A first, low estimate of how far paper strays from its colour: what nine in ten calm pixels stay under.

    Only good for finding the rules (see `_find_lines`); `_noise` is the estimate everything else uses.
    """
    quiet = difference[_calm(difference)]
    return float(np.percentile(quiet, 90.0)) if quiet.size > 1000 else 2.0


def _noise(difference: np.ndarray, lines: list[dict] = ()) -> float:
    """How far paper pixels stray from the paper colour (JPEG noise), away from anything drawn.

    The 99th percentile of the calm pixels - but only of those that are noise. A sheet also has faint things
    that are drawn: the pale rules between panels (on a sheet shrunk to 60 % they are within 20 of the paper
    and more than 1 % of it), a very pale flat garment, the glow around a halo. Counted as noise they would
    raise every threshold and the rules themselves would disappear. So the rules found are left out, and so
    is whatever is pale but SMOOTH: noise jumps from pixel to pixel, a pale area does not.
    """
    calm = _calm(difference)
    for line in lines:
        a, t = line["at"], line["thick"] // 2 + 4
        if line["horizontal"]:
            calm[max(a - t, 0):a + t + 1, max(line["start"] - 4, 0):line["end"] + 4] = False
        else:
            calm[max(line["start"] - 4, 0):line["end"] + 4, max(a - t, 0):a + t + 1] = False
    mean = cv2.blur(difference, (7, 7))
    spread = np.sqrt(np.maximum(cv2.blur(difference * difference, (7, 7)) - mean * mean, 0.0))
    smooth = ((mean > 3.0) & (spread < 0.35 * mean + 0.5)).astype(np.uint8)
    calm &= cv2.dilate(smooth, np.ones((9, 9), np.uint8)) == 0
    quiet = difference[calm]
    noise = float(np.percentile(quiet, 99.0)) if quiet.size > 1000 else 3.0
    # A JPEG is calm on empty paper and restless around everything drawn, which is where it matters: two
    # gloves 6 px apart run together through that haze when the threshold is set by the empty paper. So
    # also: how far the paper strays a little way off definite ink (beyond its soft edge, 4 to 9 px away).
    # Most ink on a sheet is print with paper around it; pale things that are drawn there (the glow of a
    # halo) are few among those pixels, hence a percentile below the top.
    ink = difference > 40.0
    if ink.any():
        away = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
        ring = (away >= 4.0) & (away <= 9.0) & (difference <= 40.0)
        for line in lines:
            a, t = line["at"], line["thick"] // 2 + 4
            if line["horizontal"]:
                ring[max(a - t, 0):a + t + 1, max(line["start"] - 4, 0):line["end"] + 4] = False
            else:
                ring[max(line["start"] - 4, 0):line["end"] + 4, max(a - t, 0):a + t + 1] = False
        if int(ring.sum()) > 1000:
            noise = max(noise, float(np.percentile(difference[ring], 90.0)))
    return noise


def _find_lines(difference: np.ndarray, low: float, shortest: int, thickest: int) -> list[dict]:
    """Separator lines: long, thin, straight, alone on the paper. -> [{"horizontal", "at", "start", "end", "thick"}]

    Rules are often very pale (in the user's example they are 38 from white at full size and 16 after
    shrinking and a JPEG), so they are not looked for in the mask the pictures are found in but by what
    makes a rule a rule: a thin ridge - darker than the paper a little above AND a little below it - that
    goes on straight for a long way. `low` is how much darker; it only has to clear the paper's noise.

    The edge of a garment is long and straight too, but has the garment on one side (no ridge). A stroke
    INSIDE a drawing can be a ridge (the outline of a white shirt, a stripe on a cuff); those are told apart
    afterwards by their ends, see `_loose_ends`.
    """
    lines = []
    reach, piece = thickest + 1, max(shortest // 2, 12)
    for horizontal in (True, False):
        m = difference if horizontal else difference.T
        # Averaged along its own direction a rule stays what it is and the noise around it goes down.
        along = cv2.blur(m, (max(shortest // 4, 5) | 1, 1))
        padded = np.pad(along, ((reach, reach), (0, 0)), mode="edge")
        ridge = along - np.maximum(padded[:-2 * reach], padded[2 * reach:])
        on = (ridge > low).astype(np.uint8)
        # Nine tenths of a stretch: a pale rule in a JPEG still has pixels missing. Pieces half the shortest
        # length count for now: where a picture stands a few pixels beside a rule there is no ridge for the
        # length of that picture (the ring of a garter 4 px from a rule) and the rule comes in pieces.
        cover = cv2.blur(on.astype(np.float32), (piece, 1), borderType=cv2.BORDER_CONSTANT)
        runs = cv2.dilate((cover >= 0.9).astype(np.uint8), np.ones((1, piece), np.uint8))
        runs &= cv2.dilate(on, np.ones((1, max(piece // 3, 3)), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(runs, connectivity=8)
        for index in range(1, count):
            x, y, w, h, _ = stats[index]
            if h > thickest + 1 or w < piece:
                continue
            band = m[y:y + h, x:x + w].max(axis=0)
            strength = float(np.median(band))
            there = np.nonzero(band >= 0.5 * strength)[0]      # the averaging above has drawn the ends out
            if len(there) == 0 or there[-1] + 1 - there[0] < piece:
                continue
            x, w = x + int(there[0]), int(there[-1] + 1 - there[0])
            band = band[there[0]:there[-1] + 1]
            # A rule is the same all along. A line of small print is a thin dark band too once its letters
            # run together (7 px print on a sheet shrunk by half), but it goes up and down from letter to letter.
            if float(np.percentile(band, 90) - np.percentile(band, 10)) > 0.45 * strength + 3.0 * low:
                continue
            # What stands close beside it. Busy on both sides: a stripe in a pattern, not a rule. One side
            # alone says nothing yet (a note may stand right above a rule); how much of the busier side is
            # taken is kept as "hug" for `_floating`.
            near = reach + 1
            floor = max(low, min(0.5 * strength, 20.0))
            sides = []
            for strip in (m[max(y - near, 0):max(y - 1, 0), x:x + w], m[y + h + 1:y + h + near, x:x + w]):
                sides.append(float((strip > floor).any(axis=0).mean()) if strip.size else 0.0)
            if min(sides) > 0.4:
                continue
            lines.append({"horizontal": horizontal, "at": int(y + h // 2), "start": int(x), "end": int(x + w), "thick": int(h),
                          "strength": strength, "hug": max(sides)})
    # A JPEG draws faint stripes beside a rule, a block away at most: the echo of a stronger line is no line.
    lines = [line for line in lines
             if not any(other is not line and other["horizontal"] == line["horizontal"] and 1 < abs(other["at"] - line["at"]) <= 9 and
                        other["strength"] >= 2.0 * line["strength"] and min(other["end"], line["end"]) - max(other["start"], line["start"]) > 0.5 * (line["end"] - line["start"])
                        for other in lines)]
    # Pieces of one rule. Short gaps always close; a long one (a rule lost where a picture and its JPEG cloud
    # stand close) only between two pieces that are each long enough to be rules.
    # (Two pieces of one rule may sit a pixel apart across it - a rule drawn in two strokes - so any two
    # pieces are compared, not only neighbours in some order.)
    merged = [dict(line) for line in sorted(lines, key=lambda l: (l["horizontal"], l["start"]))]
    joined = True
    while joined:
        joined = False
        for i, one in enumerate(merged):
            for j in range(i + 1, len(merged)):
                two = merged[j]
                if one["horizontal"] != two["horizontal"] or abs(one["at"] - two["at"]) > 1:
                    continue
                gap = max(one["start"], two["start"]) - min(one["end"], two["end"])
                lengths = (one["end"] - one["start"], two["end"] - two["start"])
                if gap <= piece or (min(lengths) >= shortest and gap <= max(lengths)):
                    longer = one if lengths[0] >= lengths[1] else two
                    one.update({"at": longer["at"], "strength": longer["strength"], "start": min(one["start"], two["start"]),
                                "end": max(one["end"], two["end"]), "thick": max(one["thick"], two["thick"]), "hug": max(one["hug"], two["hug"])})
                    del merged[j]
                    joined = True
                    break
            if joined:
                break
    merged = [line for line in merged if line["end"] - line["start"] >= shortest]
    return merged


def _line_mask(shape: tuple, lines: list[dict], grow: int = 2) -> np.ndarray:
    """The pixels of the rules, a little fattened."""
    mask = np.zeros(shape, bool)
    for line in lines:
        a, t = line["at"], line["thick"] // 2 + grow
        if line["horizontal"]:
            mask[max(a - t, 0):a + t + 1, max(line["start"], 0):line["end"]] = True
        else:
            mask[max(line["start"], 0):line["end"], max(a - t, 0):a + t + 1] = True
    return mask


def _loose_ends(difference: np.ndarray, lines: list[dict], low: float, big: int) -> list[dict]:
    """The lines that are rules of the sheet, without the straight strokes of a drawing.

    A flat white garment drawn in outline (a shirt, a pleated skirt) has long straight strokes with paper
    white on both sides, just like a rule. What differs is how they end: a rule ends in the open, on another
    rule, or in the small round corner of a frame; a stroke of a drawing is joined at BOTH ends to more of
    the drawing. Strokes that meet at a corner are followed as one bent stroke (the side seams and the hem
    of a shirt), so a chain counts by its two outer ends. A closed rectangle has no end and stays: that is
    the frame around a panel. Two parallel strokes that a small bend joins at their tips are the long sides
    of something flat and round (the ring of a garter seen from the front), never rules.
    """
    lines = list(lines)
    ink_all = difference > max(3.0 * low, 20.0)      # definite ink: the faint cloud a JPEG leaves around things joins nothing

    def tip(line, forward):
        at, end = line["at"], (line["end"] if forward else line["start"])
        return (end, at) if line["horizontal"] else (at, end)

    zone = big // 4 + 3
    while lines:
        ink = ink_all & ~_line_mask(difference.shape, lines, grow=1)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        large = np.maximum(stats[:, 2], stats[:, 3]) > big
        large[0] = False
        ends, small_at = {}, {}
        for index, line in enumerate(lines):
            for forward in (False, True):
                x, y = tip(line, forward)
                r = line["thick"] // 2 + 5
                # Joined means touching: ink that leaves the stroke itself near its end, not print that stands
                # close by (on a small sheet a note is 5 px from a rule). The stroke's own pixels are not in
                # `ink`, so whatever is labelled in this box lies around them.
                across, back, on = line["thick"] // 2 + 2, (zone if forward else 2), (2 if forward else zone)
                if line["horizontal"]:
                    here = labels[max(y - across, 0):y + across + 1, max(x - back, 0):x + on + 1]
                else:
                    here = labels[max(y - back, 0):y + on + 1, max(x - across, 0):x + across + 1]
                here = np.unique(here)
                here = here[here > 0]
                joined = bool(large[here].any())
                small_at[(index, forward)] = set(int(v) for v in here[~large[here]])
                partner = None
                for other_index, other in enumerate(lines):
                    if other["horizontal"] == line["horizontal"]:
                        continue
                    for other_forward in (False, True):
                        ox, oy = tip(other, other_forward)
                        if abs(ox - x) <= r + 2 and abs(oy - y) <= r + 2:
                            partner = (other_index, other_forward)
                ends[(index, forward)] = (joined, partner)

        def outer(index, forward, seen):
            """What the far end of the chain through this end is joined to: True = more of a drawing."""
            joined, partner = ends[(index, forward)]
            if partner is None:
                return joined
            if partner in seen:
                return False            # a closed frame
            seen.add(partner)
            return outer(partner[0], not partner[1], seen)

        drop = {index for index in range(len(lines))
                if outer(index, False, {(index, False)}) and outer(index, True, {(index, True)})}
        for (index, forward), mine in small_at.items():
            for (other, other_forward), theirs in small_at.items():
                a, b = lines[index], lines[other]
                if other > index and a["horizontal"] == b["horizontal"] and 1 < abs(a["at"] - b["at"]) <= 2 * big and mine & theirs:
                    drop |= {index, other}
        if not drop:
            break
        lines = [line for index, line in enumerate(lines) if index not in drop]
    return lines


def _floating(lines: list[dict], shape: tuple, reach: int, shortest: int) -> list[dict]:
    """The lines that hold on to the sheet, without short strokes that hang in the open.

    A rule belongs to a frame of rules: it ends near another rule or near the edge of the sheet. The
    straight top of a frill or the flat side of a ring is found as a line too, but it ends nowhere, and it
    has its own picture along it ("hug"). So a line that is not held at both ends has to be clear of things,
    and one held at neither end long as well.
    """
    height, width = shape
    lines = list(lines)
    while True:
        def held(line, forward):
            tip = line["end"] if forward else line["start"]
            limit = width if line["horizontal"] else height
            if tip <= reach // 2 or tip >= limit - reach // 2:
                return True
            return any(other["horizontal"] != line["horizontal"] and abs(other["at"] - tip) <= reach and
                       other["start"] - reach <= line["at"] <= other["end"] + reach for other in lines)

        keep = []
        for line in lines:
            ends = held(line, False) + held(line, True)
            long, clear = line["end"] - line["start"] >= 3 * shortest, line["hug"] <= 0.6
            if ends == 2 or (clear and (ends == 1 or long)):
                keep.append(line)
        if len(keep) == len(lines):
            return keep
        lines = keep


def _cells(shape: tuple, lines: list[dict], reach: int) -> tuple[np.ndarray, np.ndarray]:
    """The sheet cut into cells by its separator lines. -> (cell number per pixel, wall mask)

    Drawn rules stop short of each other; a rule is carried on to the rule (or the border) it points at when
    that is near, otherwise cells would leak into each other through the corners.
    """
    height, width = shape
    wall = np.zeros(shape, np.uint8)
    for line in lines:
        across = [other for other in lines if other["horizontal"] != line["horizontal"]]
        limit = width if line["horizontal"] else height
        start, end = line["start"], line["end"]
        for forward in (False, True):
            tip = end if forward else start
            targets = [limit if forward else 0]
            for other in across:
                if other["start"] - reach <= line["at"] <= other["end"] + reach:
                    targets.append(other["at"])
            ahead = [t for t in targets if (t >= tip - 2 if forward else t <= tip + 2) and abs(t - tip) <= reach]
            if ahead:
                nearest = min(ahead, key=lambda t: abs(t - tip))
                if forward:
                    end = max(end, nearest)
                else:
                    start = min(start, nearest)
        if line["horizontal"]:
            wall[max(line["at"] - 1, 0):line["at"] + 2, max(start, 0):min(end + 1, width)] = 1
        else:
            wall[max(start, 0):min(end + 1, height), max(line["at"] - 1, 0):line["at"] + 2] = 1
    _, cells = cv2.connectedComponents((1 - wall).astype(np.uint8), connectivity=4)
    return cells, wall


def _cell_at(cells: np.ndarray, box) -> int:
    """The cell a box lies in: the one most of it covers (its middle may sit on a wall)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    patch = cells[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)].ravel()
    patch = patch[patch > 0]
    return int(np.bincount(patch).argmax()) if patch.size else 0


def _group_text(boxes: np.ndarray, tall: np.ndarray, cell_of: np.ndarray, share: float) -> list[list[int]]:
    """Boxes -> pieces of text lines: neighbours on one line of one cell, no further apart than they are tall.

    `share`: how much of the lower box's height the two must share to count as standing on one line.
    Boxes that lie in each other (a stroke inside the box of its line) always belong together.
    """
    count = len(boxes)
    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = np.argsort(boxes[:, 0])
    reach_most = float(tall.max()) if count else 0.0
    for a_pos, a in enumerate(order):
        for b in order[a_pos + 1:]:
            if boxes[b, 0] > boxes[a, 2] + reach_most:
                break
            if cell_of[a] != cell_of[b]:
                continue
            overlap = min(boxes[a, 3], boxes[b, 3]) - max(boxes[a, 1], boxes[b, 1])
            gap = boxes[b, 0] - boxes[a, 2]
            across = min(boxes[a, 2], boxes[b, 2]) - boxes[b, 0]
            inside = overlap > 0 and across >= 0.5 * min(boxes[a, 2] - boxes[a, 0], boxes[b, 2] - boxes[b, 0]) and \
                overlap >= 0.5 * min(boxes[a, 3] - boxes[a, 1], boxes[b, 3] - boxes[b, 1])
            if inside or (gap <= max(tall[a], tall[b]) and overlap >= share * min(tall[a], tall[b])):
                parent[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for i in range(count):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def _union(boxes) -> tuple:
    boxes = np.asarray(boxes)
    return (int(boxes[:, 0].min()), int(boxes[:, 1].min()), int(boxes[:, 2].max()), int(boxes[:, 3].max()))


def _reddish(drop: np.ndarray) -> np.ndarray:
    """Whether ink is red, from how much it takes away from the paper in each channel (..., 3).

    Thin small print is never the ink's full colour, only the paper tinted towards it; what stays the same
    however thin the stroke is the proportion between the channels. Red ink takes green and blue and
    leaves red.
    """
    least, most = np.minimum(drop[..., 1], drop[..., 2]), np.maximum(drop[..., 1], drop[..., 2])
    # Measured after JPEG (colour is stored at half resolution there): red ink (200, 30, 45) arrives as
    # (134, 65, 75) in 14 px print and as (199, 164, 172) in 8 px print at quality 70; grey and navy ink
    # keep red the most taken. Green and blue go alike: a pale yellow (a halo ring) takes blue alone.
    return (least - drop[..., 0] > np.maximum(14.0, 0.22 * least)) & (least > 0.55 * most)


def _is_red(rgb: np.ndarray, difference: np.ndarray, box, strong: float, background: np.ndarray) -> bool:
    """Whether the ink in a box is red (the colour a sheet marks guesses with)."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(x0, 0), max(y0, 0)
    patch, d = rgb[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32), difference[y0:y1, x0:x1].ravel()
    if d.size == 0 or d.max() <= strong:
        return False
    ink = patch[d >= max(strong, 0.6 * float(np.percentile(d, 95)))]
    if len(ink) == 0:
        return False
    return bool(_reddish(background - np.median(ink, axis=0)))


def _red_runs(rgb: np.ndarray, difference: np.ndarray, box, strong: float, background: np.ndarray) -> list[tuple[int, int, bool]]:
    """Without OCR: a piece of text cut where its ink changes between red and not red. -> [(x0, x1, red)]"""
    x0, y0, x1, y1 = (int(v) for v in box)
    patch, d = rgb[y0:y1, x0:x1].astype(np.float32), difference[y0:y1, x0:x1]
    ink = d > strong
    height = max(y1 - y0, 1)
    runs, start, state = [], None, None
    smooth = max(height // 2, 2)
    # The colour is judged on the ink of a few columns together, not pixel by pixel: in 8 px print after a
    # JPEG no single pixel is plainly red, their average is.
    ink_s = np.convolve(ink.sum(axis=0), np.ones(smooth), "same")
    drop = (background - patch) * ink[..., None]
    drop_s = np.stack([np.convolve(drop[..., c].sum(axis=0), np.ones(smooth), "same") for c in range(3)], axis=-1)
    red_s = _reddish(drop_s / np.maximum(ink_s, 1.0)[:, None])
    for x in range(x1 - x0):
        if ink_s[x] == 0:
            continue
        now = bool(red_s[x])
        if state is None:
            start, state = x, now
        elif now != state:
            runs.append((x0 + start, x0 + x, state))
            start, state = x, now
    if state is not None:
        runs.append((x0 + start, x1, state))
    merged = []
    for run in runs:                             # a sliver of the other colour is an edge, not a word
        if merged and (run[1] - run[0] < height * 0.8 or merged[-1][2] == run[2]):
            merged[-1] = (merged[-1][0], run[1], merged[-1][2])
        else:
            merged.append(run)
    return merged


# ---------------------------------------------------------------------------------------------------------
# Reading a sheet picture: the text


# How the text pieces are set out for the reader, several times over: print height in pixels, gap between
# the pieces of one row, space between rows. Windows drops a short word now and then ("후면" alone on a
# line) and what it drops depends on such details, so each piece is read in every setting and the reading
# most settings agree on is kept.
_RENDERINGS = ((40, 90, 34), (58, 140, 60), (30, 60, 26))


def _read_text(rgb: np.ndarray, background: np.ndarray, rows: list[list[dict]], log) -> dict:
    """OCR of all text pieces at once. -> {"languages": [...], "reason": str}; fills piece["read"].

    Windows reads a whole sheet badly (the pictures confuse it, most captions are lost), so the pieces of
    text found by layout are set out again on clean paper, one row of the sheet per line and enlarged to a
    comfortable size, and that page is read. Each word comes back to the piece it was cut from.
    piece["read"] = {language: [words of rendering 1, words of rendering 2, ...]}
    """
    pictures, placed = [], []
    for print_height, gap, leading in _RENDERINGS:
        pages, page, y, page_width = [], [], 30, 400
        for row in rows:
            height = max(p["box"][3] - p["box"][1] for p in row)
            scale = float(np.clip(print_height / max(height, 1), 0.75, 5.0))
            pad = max(3, int(round(height * 0.3)))
            x, line_height, items, previous = 40, 0, [], None
            for piece in sorted(row, key=lambda p: p["box"][0]):
                x0, y0, x1, y1 = piece["box"]
                crop_box = (max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, rgb.shape[1]), min(y1 + pad, rgb.shape[0]))
                crop = Image.fromarray(rgb[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]])
                crop = crop.resize((max(int(crop.width * scale), 1), max(int(crop.height * scale), 1)), Image.LANCZOS)
                if previous is not None:
                    x += gap
                if x + crop.width > ocr_win.MAX_SIDE - 40 and items:      # a very long row goes on below
                    for item in items:
                        page.append(item[:3] + (y + (line_height - item[1].height) // 2,) + item[3:])
                    y += line_height + leading
                    x, line_height, items = 40, 0, []
                items.append((piece, crop, x, crop_box, scale))
                x += crop.width
                previous = x1
                line_height = max(line_height, crop.height)
                page_width = max(page_width, x + 40)
            if y + line_height + 30 > 6000 and page:
                pages.append(page)
                page, y = [], 30
            for item in items:
                page.append(item[:3] + (y + (line_height - item[1].height) // 2,) + item[3:])
            y += line_height + leading
        if page:
            pages.append(page)
        for page in pages:
            tall = max(at_y + crop.height for _, crop, _, at_y, _, _ in page) + 30
            canvas = Image.new("RGB", (min(page_width, ocr_win.MAX_SIDE), tall), tuple(int(v) for v in background))
            for _, crop, at_x, at_y, _, _ in page:
                canvas.paste(crop, (at_x, at_y))
            pictures.append(canvas)
            placed.append(page)
    for row in rows:
        for piece in row:
            piece["read"] = {}
    if not pictures:
        return {"languages": [], "reason": "글자가 없습니다", "missing": []}
    answer = ocr_win.recognize(pictures)
    if not answer["available"]:
        return {"languages": [], "reason": answer["reason"], "missing": answer.get("missing", [])}
    for page, result in zip(placed, answer["results"]):
        for language in answer["languages"]:
            got: dict[int, list] = {}
            for line in result.get(language, []):
                for word in line:
                    wx0, wy0, wx1, wy1 = word["box"]
                    cx, cy = (wx0 + wx1) / 2, (wy0 + wy1) / 2
                    for piece, crop, at_x, at_y, crop_box, scale in page:
                        if at_x - 8 <= cx <= at_x + crop.width + 8 and at_y - 8 <= cy <= at_y + crop.height + 8:
                            box = (crop_box[0] + (wx0 - at_x) / scale, crop_box[1] + (wy0 - at_y) / scale,
                                   crop_box[0] + (wx1 - at_x) / scale, crop_box[1] + (wy1 - at_y) / scale)
                            got.setdefault(id(piece), []).append({"text": word["text"], "box": box})
                            break
            for piece, *_ in page:
                piece["read"].setdefault(language, []).append(sorted(got.get(id(piece), []), key=lambda w: w["box"][0]))
    return {"languages": answer["languages"], "reason": answer["reason"], "missing": answer.get("missing", [])}


def _agreed(readings: list[list[dict]]) -> list[dict]:
    """Of several readings of one piece, the one most of them give (empty ones have no say)."""
    texts = ["".join(w["text"] for w in words) for words in readings]
    filled = [t for t in texts if t]
    if not filled:
        return []
    def one_script(text):
        # When no two agree, the reading in a single script is the likelier one ("쇼트 부츠" over "쇼트 E츠").
        signs = [c for c in text if c.isalpha()]
        kinds = [sum("\uac00" <= c <= "\ud7a3" for c in signs), sum("\u3040" <= c <= "\u9fff" for c in signs), sum(c.isascii() for c in signs)]
        return max(kinds) / len(signs) if signs else 0.0

    best = max(set(filled), key=lambda t: (filled.count(t), one_script(t), -texts.index(t)))
    return readings[texts.index(best)]


def _hangul_share(text: str) -> float:
    """Share of Hangul among what was read, digits and plain punctuation aside.

    Korean read by the Korean reader is nearly all Hangul. Japanese read by it comes out as Hangul mixed
    with odd kanji, Latin letters and marks, and those marks count against it here.
    """
    signs = [c for c in text if not c.isspace() and not c.isdigit() and c not in "()[]·•,.:~-"]
    return sum("\uac00" <= c <= "\ud7a3" for c in signs) / len(signs) if signs else 0.0


def _join_words(words: list[dict], height: float) -> str:
    """Words back into a text: a space where there is room between them and a script that writes spaces."""
    text = ""
    for index, word in enumerate(words):
        if index:
            gap = word["box"][0] - words[index - 1]["box"][2]
            a, b = words[index - 1]["text"][-1:], word["text"][:1]
            spaced = all("\uac00" <= c <= "\ud7a3" or (c.isascii() and c.isalnum()) for c in (a, b))
            if gap > (0.22 if spaced else 0.9) * height:
                text += " "
        text += word["text"]
    return _repair_korean(_repair(text))


def _repair(text: str) -> str:
    """Small print misread in ways that are known: ボ read as ポ, the kanji 二 read as the katakana ニ.

    A known word (the lists above) that differs from the text only in its voiced marks is put back as the
    list writes it; nothing else is touched.
    """
    text = text.replace("ニ段", "二段")
    plain = _plain(text)
    if len(plain) != len(text):
        return text
    known = {word for words, _, _, _, _ in _PART_WORDS for word in words} | set(_DESCRIBING)
    for word in sorted(known, key=len, reverse=True):
        if len(word) < 3 or not re.search("[\u3040-\u30ff]", word):
            continue
        key, at = _plain(word), 0
        if len(key) != len(word):
            continue
        while True:
            at = plain.find(key, at)
            if at < 0:
                break
            if _plain(text[at:at + len(key)]) == key:
                text = text[:at] + word + text[at + len(key):]
            at += len(key)
    return text


def _repair_korean(text: str) -> str:
    """A Korean word of the lists read with one syllable wrong ("뙁은 머리" for "땋은 머리") put right.

    Only words of four syllables or more: among shorter ones two different words are one syllable apart.
    """
    known = [word for words, _, korean, _, _ in _PART_WORDS for word in words + (korean,)] + list(_DESCRIBING.values())
    for word in sorted({w for w in known if len(w.replace(" ", "")) >= 4 and re.search("[\uac00-\ud7a3]", w)}, key=len, reverse=True):
        for at in range(len(text) - len(word) + 1):
            window = text[at:at + len(word)]
            wrong = [i for i in range(len(word)) if window[i] != word[i]]
            if len(wrong) == 1 and "\uac00" <= window[wrong[0]] <= "\ud7a3" and "\uac00" <= word[wrong[0]] <= "\ud7a3":
                text = text[:at] + word + text[at + len(word):]
    # Three syllables: only when the wrong one differs in a single letter of the syllable ("몰레로" -> "볼레로").
    for word in sorted({w for w in known if len(w) == 3 and all("\uac00" <= c <= "\ud7a3" for c in w)}):
        for at in range(len(text) - 2):
            window = text[at:at + 3]
            wrong = [i for i in range(3) if window[i] != word[i]]
            if len(wrong) == 1 and "\uac00" <= window[wrong[0]] <= "\ud7a3":
                a, b = ord(window[wrong[0]]) - 0xac00, ord(word[wrong[0]]) - 0xac00
                letters = ((a // 588 != b // 588), (a % 588 // 28 != b % 588 // 28), (a % 28 != b % 28))
                if sum(letters) == 1:
                    text = text[:at] + word + text[at + 3:]
    return text


def _leading_number(words: list[dict]) -> tuple[str, tuple] | None:
    """The digits a reading starts with ("1", "2", "h" -> "12") and their box."""
    digits = []
    for word in words:
        if word["text"].isdigit() and (not digits or word["box"][0] - digits[-1]["box"][2] < 0.8 * (word["box"][3] - word["box"][1])):
            digits.append(word)
        else:
            break
    number = "".join(w["text"] for w in digits)
    return (number, _union([w["box"] for w in digits])) if 1 <= len(number) <= 2 else None


def _choose_readings(rows: list[list[dict]]) -> None:
    """Sets piece["words"] and piece["text"]: each piece in the language it is written in.

    Two readers are asked, the Japanese and the Korean one. Each makes nonsense of the other's script, so
    the sheet as a whole decides which one to believe for Korean, and a single piece goes against the
    sheet only when it is plainly Korean (a Korean note on a Japanese sheet). Latin print both can read;
    the Korean reader does it better. A number a piece starts with (the panel number) is what most of all
    readings say: each reader garbles bold digits now and then ("11" -> "줨1", "12" -> "1 2").
    """
    pieces = [piece for row in rows for piece in row]
    weight = total = 0.0
    for piece in pieces:
        read = piece.get("read", {})
        piece["by"] = {language: _agreed(readings) for language, readings in read.items()}
        korean = "".join(w["text"] for w in piece["by"].get("ko", []))
        piece["hangul"] = _hangul_share(korean)
        if korean:
            weight += piece["hangul"] * len(korean)
            total += len(korean)
    sheet_korean = total > 0 and weight / total >= 0.5
    for piece in pieces:
        japanese, korean = piece["by"].get("ja", []), piece["by"].get("ko", [])
        hangul = sum("\uac00" <= c <= "\ud7a3" for w in korean for c in w["text"])
        japanese_text = "".join(w["text"] for w in japanese)
        kana = sum("\u3040" <= c <= "\u30ff" or "\u4e00" <= c <= "\u9fff" for c in japanese_text)
        if korean and (not japanese or (piece["hangul"] >= 0.5 if sheet_korean else piece["hangul"] >= 0.85 and hangul >= 2)):
            words = korean
        elif japanese and (kana >= 0.3 * len(japanese_text) or not korean):
            words = japanese
        elif korean:
            def clean(reading):
                text = "".join(w["text"] for w in reading)
                return sum(c.isascii() and c.isalnum() for c in text) - 2 * sum(not c.isascii() for c in text)
            words = korean if clean(korean) >= clean(japanese) else japanese
        else:
            others = [w for language, w in piece["by"].items() if language not in ("ja", "ko") and w]
            words = others[0] if others else []
        chosen_by = next((language for language, reading in piece["by"].items() if reading is words), None)
        words = [dict(w) for w in words]
        # The reader of the other script has a say only with two digits: of Korean it makes "0 ト フ ト ...".
        votes = [n for language, readings in piece.get("read", {}).items() for n in (_leading_number(r) for r in readings)
                 if n and (language == chosen_by or len(n[0]) == 2)]
        numbers = [n for n, _ in votes]
        piece["number_votes"] = max((numbers.count(n) for n in set(numbers)), default=0)
        own = _leading_number(words) if words else None
        # One reading alone saw a number, and the chosen one starts to the right of it: the chosen reading
        # skipped the bold digits ("11 glasses" read as "glasses" five times out of six).
        alone = len(set(numbers)) == 1 and own is None and bool(words) and words[0]["box"][0] >= votes[0][1][2] - 1
        if words and (len(votes) >= 2 or alone):
            number = max(set(numbers), key=numbers.count)
            box = next(b for n, b in votes if n == number)
            if own is None or own[0] != number:
                if own is not None:
                    keep = [w for w in words if w["box"][0] >= own[1][2] - 1]
                elif words[0]["box"][2] - words[0]["box"][0] <= 1.7 * (box[2] - box[0]) and abs(words[0]["box"][0] - box[0]) <= 0.6 * (box[2] - box[0]):
                    keep = words[1:]            # the first word is the number, misread
                else:
                    keep = [w for w in words if (w["box"][0] + w["box"][2]) / 2 > box[2]]
                words = [{"text": number, "box": box}] + keep
        piece["words"] = words
        piece["text"] = _join_words(words, piece["box"][3] - piece["box"][1])


# "01 name", "1. name", "(1) name", "#1 name", "No.1 name", "No 1 name"
_HEADING = re.compile(r"^(?:[\(\[#]|n[o0][.:]?\s*|№\s*)?\s*([0-9OoIl|]{1,2})\s*[\)\].:、,]?\s*(\D.*)?$", re.IGNORECASE)


def _heading(text: str) -> tuple[str, str] | None:
    """("01", name) when a text starts like the heading of a panel."""
    match = _HEADING.match(unicodedata.normalize("NFKC", text).strip())
    if not match:
        return None
    digits = match.group(1)
    if not any(c.isdigit() for c in digits):
        return None
    number = digits.translate(str.maketrans("OoIl|", "00111"))
    name = (match.group(2) or "").strip(" .:-'\"`|")
    if name[:1] in ("/", "%", "+", "="):        # "3/4 view" is a caption, not panel 3
        return None
    return number.zfill(2), name


# ---------------------------------------------------------------------------------------------------------
# Reading a sheet picture: cutting a picture out


def _cut(rgb: np.ndarray, difference: np.ndarray, labels: np.ndarray, ids, background: np.ndarray,
         weak: float, strong: float, pure: float, wide: float = 3.0, holes_as: str | None = None) -> tuple[Image.Image, tuple, dict] | None:
    """One picture of the sheet as RGBA without the paper. -> (image, box in the sheet, {"holes", "share"})

    The paper colour is no key: white cuffs, white frills and a pale halo are as light as the paper. What
    decides is where a pixel is:
      * what the drawn blob encloses stays, unless it is exactly paper and wide (the inside of a ring, the
        open back of a swimsuit): a white cuff is shaded, the paper is not, and a narrow strip of pure
        white is a stripe or a highlight more often than a gap (`wide`: half its width in pixels);
      * ... unless such paper-white openings are MOST of what the outline encloses: then the picture is a
        line drawing of something white (a shirt in flat anime colouring: outline, a few seams, the rest
        pure white) and its inside is the garment, not a hole. A ring or an open back is less than the
        part around it. The answer comes back as "holes": "kept" | "open" (None when nothing paper-white
        is enclosed) with the share that was in question; `holes_as` forces one or the other;
      * the outermost one or two pixels are a blend of the part and the paper. Their opacity is how far
        they are from the paper towards the most coloured pixel next to them, and they take that pixel's
        colour, so no light fringe is left on a dark background.
    """
    ids = np.asarray(list(ids))
    ys, xs = np.nonzero(np.isin(labels, ids))
    if len(xs) == 0:
        return None
    pad = 6
    x0, y0 = max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0)
    x1, y1 = min(int(xs.max()) + 1 + pad, rgb.shape[1]), min(int(ys.max()) + 1 + pad, rgb.shape[0])
    colour = rgb[y0:y1, x0:x1].astype(np.float32)
    d = difference[y0:y1, x0:x1]
    local = labels[y0:y1, x0:x1]
    core = np.isin(local, ids)
    foreign = (local > 0) & ~core
    # Holes: not ours, not reachable from the frame.
    regions, count = ndimage.label(~core)
    frame = np.zeros_like(core)
    frame[0, :] = frame[-1, :] = frame[:, 0] = frame[:, -1] = True
    outside_ids = np.unique(regions[frame & ~core])
    holes = ~core & ~np.isin(regions, outside_ids)
    mask = core.copy()
    state = {"holes": None, "share": 0.0}
    if holes.any():
        hole_regions, hole_count = ndimage.label(holes)
        openings = []
        for index, where in enumerate(ndimage.find_objects(hole_regions), start=1):
            hole = hole_regions[where] == index
            inner = ndimage.binary_erosion(hole)
            sample = d[where][inner if inner.sum() >= 4 else hole]
            is_paper = float((sample <= pure).mean()) >= 0.9
            if is_paper:
                # A white stripe on a collar is pure white too, and enclosed. It is narrow; an opening one
                # looks through (a ring, an open back) is wide. Narrow ones stay with the part.
                is_paper = hole.sum() >= 40 and float(ndimage.distance_transform_edt(np.pad(hole, 1)).max()) >= wide
            if is_paper:
                openings.append((where, hole))
            else:
                mask[where] |= hole
        if openings:
            opened = sum(int(hole.sum()) for _, hole in openings)
            state["share"] = round(opened / float(core.sum() + holes.sum()), 3)
            state["holes"] = holes_as if holes_as in ("kept", "open") else ("kept" if state["share"] > 0.5 else "open")
            if state["holes"] == "kept":
                for where, hole in openings:
                    mask[where] |= hole
    # The blended edge.
    eight = np.ones((3, 3), bool)
    ring1 = mask & ndimage.binary_dilation(~mask, eight)
    ring2 = mask & ~ring1 & ndimage.binary_dilation(ring1, eight)
    ring0 = ~mask & ndimage.binary_dilation(mask, eight) & ~foreign
    inside_d = np.where(mask, d, 0.0)
    height, width = mask.shape
    key = inside_d.astype(np.int64) * (height * width) + np.arange(height * width, dtype=np.int64).reshape(height, width)
    best = ndimage.maximum_filter(key, size=5, mode="constant", cval=0)
    best_d = (best // (height * width)).astype(np.float32)
    best_colour = colour.reshape(-1, 3)[best % (height * width)]
    towards = best_colour - background
    share = (colour - background) * towards
    share = share.sum(axis=2) / np.maximum((towards * towards).sum(axis=2), 1.0)
    share = np.clip(share, 0.0, 1.0)
    # Past the outline the colour falls again (white cloth behind a dark line): that pixel is no blend.
    peak = ndimage.maximum_filter(np.where(ring1, d, 0.0), size=3)
    blended = ring1 | (ring2 & ~(peak > d + 10.0)) | ring0
    definite = best_d > max(weak + 2.0, 12.0)
    alpha = mask.astype(np.float32)
    use = blended & definite
    alpha[use] = share[use]
    alpha[ring0 & ~definite] = 0.0
    out = colour.copy()
    out[use] = best_colour[use]
    # Under transparent pixels: the nearest colour of the part, so that scaling the picture later cannot
    # pull paper white into its edge.
    solid = alpha > 0.5
    if solid.any():
        nearest = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
        empty = alpha <= 0.0
        out[empty] = out[nearest[0][empty], nearest[1][empty]]
    rgba = np.dstack([np.clip(out, 0, 255), alpha * 255.0]).round().astype(np.uint8)
    ys, xs = np.nonzero(rgba[..., 3] > 0)
    if len(xs) == 0:
        return None
    margin = max(4, int(round(0.02 * max(xs.max() - xs.min(), ys.max() - ys.min()))))
    bx0, by0 = int(xs.min()), int(ys.min())
    bx1, by1 = int(xs.max()) + 1, int(ys.max()) + 1
    trimmed = Image.new("RGBA", (bx1 - bx0 + 2 * margin, by1 - by0 + 2 * margin), (0, 0, 0, 0))
    piece = rgba[by0:by1, bx0:bx1]
    canvas = np.asarray(trimmed).copy()
    canvas[margin:margin + piece.shape[0], margin:margin + piece.shape[1]] = piece
    # The margin has no colour of its own; give it the part's, for the same reason as above.
    solid = canvas[..., 3] > 127
    if solid.any():
        nearest = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
        empty = canvas[..., 3] == 0
        canvas[empty, :3] = canvas[nearest[0][empty], nearest[1][empty], :3]
    return Image.fromarray(canvas, "RGBA"), (x0 + bx0, y0 + by0, x0 + bx1, y0 + by1), state


# ---------------------------------------------------------------------------------------------------------
# Reading a sheet picture: from blobs and words to parts


def _zones(lines: list[dict], width: int, height: int, shortest: int) -> tuple[int | None, int | None, list[dict]]:
    """(y of the rule under the title, y of the rule over the footer, the lines without strokes of the title)

    Such a rule runs the whole width of the frame of rules and has no rule on its outer side. The strip on
    its outer side holds the title or the footer and never a part (`_analyse` still checks that nothing tall
    stands there: a full-width rule between two rows of panels is no such rule). Short "lines" found in
    that strip are strokes of large letters (the ㅣ of a Korean title is as long as a short rule) and go.
    """
    across = [line for line in lines if line["horizontal"]]
    if not across:
        return None, None, lines
    span = max(line["end"] for line in across) - min(line["start"] for line in across)
    full = sorted((line for line in across if line["end"] - line["start"] >= 0.9 * span and line["end"] - line["start"] >= 0.5 * width),
                  key=lambda line: line["at"])
    if not full:
        return None, None, lines

    def outside(line, rule, above):
        if line["horizontal"]:
            return line["at"] < rule["at"] - 2 if above else line["at"] > rule["at"] + 2
        return line["end"] <= rule["at"] + 2 if above else line["start"] >= rule["at"] - 2

    header = footer = None
    top, bottom = full[0], full[-1]
    if top["at"] < 0.3 * height and not any(outside(l, top, True) and l["end"] - l["start"] >= 3 * shortest for l in lines if l is not top):
        header = top["at"]
        lines = [l for l in lines if l is top or not outside(l, top, True)]
    if bottom is not top and bottom["at"] > 0.7 * height and \
            not any(outside(l, bottom, False) and l["end"] - l["start"] >= 3 * shortest for l in lines if l is not bottom):
        footer = bottom["at"]
        lines = [l for l in lines if l is bottom or not outside(l, bottom, False)]
    return header, footer, lines


def _dp_assign(object_x: list[float], caption_x: list[float]) -> list[int]:
    """Objects (left to right) -> index of their caption (left to right): in order, each caption at least one."""
    m, n = len(object_x), len(caption_x)
    far = float("inf")
    cost = [[far] * (n + 1) for _ in range(m + 1)]
    step = [[0] * (n + 1) for _ in range(m + 1)]
    cost[0][0] = 0.0
    for i in range(1, m + 1):
        for j in range(1, min(i, n) + 1):
            here = abs(object_x[i - 1] - caption_x[j - 1])
            same, new = cost[i - 1][j], cost[i - 1][j - 1]
            cost[i][j], step[i][j] = (same + here, 0) if same <= new else (new + here, 1)
    answer, j = [0] * m, n
    for i in range(m, 0, -1):
        answer[i - 1] = j - 1
        j -= step[i][j]
    return answer


def _analyse(rgb: np.ndarray, log, use_ocr: bool = True) -> dict:
    """Everything found in a sheet picture, in pixels of that picture, before any file is written."""
    warnings = []

    def warn(text):
        warnings.append(text)
        log("  ! " + text)

    background = _background(rgb)
    sheet_box, illustration_box = _split(rgb, background)
    ox, oy = sheet_box[0], sheet_box[1]
    sheet = np.ascontiguousarray(rgb[sheet_box[1]:sheet_box[3], sheet_box[0]:sheet_box[2]])
    if sheet.shape[0] < 64 or sheet.shape[1] < 64:
        raise RuntimeError("그림에서 분해도(밝은 바탕의 시트 부분)를 찾지 못했습니다. 파츠 그림이 밝은 단색 바탕 위에 놓인 그림이어야 합니다.")
    d = _difference(sheet, background)
    height, width = d.shape
    side = min(height, width)
    tallest_text = 0.055 * side        # no line of text on a sheet is taller than this; pictures are
    # The rules first, by their own measure, then the noise without them (see _noise for why in this order).
    shortest, thickest = max(24, int(0.06 * side)), max(3, int(round(0.006 * side)))
    low = max(4.0, _first_noise(d) + 2.5)
    lines = _loose_ends(d, _find_lines(d, low, shortest, thickest), low, big=shortest // 2)
    lines = _floating(lines, d.shape, int(0.07 * side), shortest)
    header, footer, lines = _zones(lines, width, height, shortest)
    noise = _noise(d, lines)
    weak = float(np.clip(noise * 1.5 + 3.0, 8.0, 22.0))
    strong = max(24.0, 2.2 * weak)
    pure = float(np.clip(noise + 1.0, 4.0, weak - 1.0))
    line_pixels = _line_mask(d.shape, lines)
    cells, wall = _cells(d.shape, lines, reach=int(0.07 * side))

    # Blobs: pale pixels count when they hang on definite ones (a pale halo, a white frill with its shading).
    weak_mask = ((d > weak) & ~line_pixels).astype(np.uint8)
    _, weak_labels = cv2.connectedComponents(weak_mask, connectivity=8)
    keep = np.zeros(int(weak_labels.max()) + 1, bool)
    keep[np.unique(weak_labels[(d > strong) & ~line_pixels])] = True
    # ... and a large, solid pale area is a part by itself: a light grey vest in flat colours has no pixel of
    # definite ink at all. (Noise makes specks and thin clouds, never a solid area the size of a heading.)
    solid = cv2.erode(weak_mask, np.ones((5, 5), np.uint8))
    sizes = np.bincount(weak_labels[solid > 0], minlength=len(keep))
    keep |= sizes >= max(400.0, 6.0 * tallest_text ** 2 * 0.25)
    keep[0] = False
    count, labels, stats, _ = cv2.connectedComponentsWithStats(keep[weak_labels].astype(np.uint8), connectivity=8)
    boxes = np.stack([stats[:, 0], stats[:, 1], stats[:, 0] + stats[:, 2], stats[:, 1] + stats[:, 3]], axis=1).astype(np.int32)
    areas = stats[:, 4]

    # Text or picture. A line of small print can run together into one long blob, so length says nothing;
    # but no glyph is long in definite ink, no line of text is tall, and no stroke of a letter is thick.
    # How tall print is on this sheet is not known beforehand: a first guess from the size of the sheet
    # finds the glyphs, their usual height then says how tall a line can be (a title is about 2.5 times
    # the small print; below that a small picture - a glove, a bow - must not pass for text).
    ink = ((d > 70) & ~line_pixels).astype(np.uint8)
    ink_count, ink_labels, ink_stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    ink_long = np.maximum(ink_stats[:, 2], ink_stats[:, 3])
    blob_of_ink = np.zeros(ink_count, np.int64)
    blob_of_ink[ink_labels[ink > 0]] = labels[ink > 0]
    longest_ink = np.zeros(count)
    np.maximum.at(longest_ink, blob_of_ink[1:], ink_long[1:])
    thickness = np.zeros(count)
    np.maximum.at(thickness, labels[ink > 0], 2.0 * cv2.distanceTransform(ink, cv2.DIST_L2, 3)[ink > 0])
    alive = np.ones(count, bool)
    alive[0] = False
    alive &= (areas >= 3)
    blob_height = boxes[:, 3] - boxes[:, 1]
    blob_width = boxes[:, 2] - boxes[:, 0]
    # A thin outline around nearly the whole sheet is a frame too thick or too crooked to be found as rules,
    # not a picture; as a blob it would swallow whatever it is given to.
    hollow = alive & (blob_width >= 0.85 * width) & (blob_height >= 0.85 * height) & (areas < 0.1 * blob_width * blob_height)
    if hollow.any():
        alive &= ~hollow
        log("  시트 전체를 두른 테두리는 그림으로 보지 않고 뺐습니다.")
    if int(alive.sum()) > 8000:
        raise RuntimeError(f"바탕이 단색이 아니거나 무늬·잡티가 많아 읽을 수 없습니다 (작은 얼룩 {int(alive.sum())}개). "
                           "파츠 그림이 밝은 단색 바탕 위에 놓인 분해도여야 합니다.")
    # ... unless something tall stands there: then it is a row of panels, not a title or a footer.
    if header is not None and (blob_height[alive & (boxes[:, 3] <= header + 1)] > 0.62 * header).any():
        header = None
    if footer is not None and (blob_height[alive & (boxes[:, 1] >= footer - 1)] > 0.62 * (height - footer)).any():
        footer = None
    in_zone = np.zeros(count, bool)
    if header is not None:
        in_zone |= alive & (boxes[:, 3] <= header + 1)
    if footer is not None:
        in_zone |= alive & (boxes[:, 1] >= footer - 1)
    text_height = 0.02 * side
    for _ in range(2):
        is_picture = alive & ((blob_height > tallest_text) | (longest_ink > tallest_text))
        small = np.nonzero(alive & ~is_picture)[0]
        glyph_like = small[(blob_height[small] >= 5) & (blob_width[small] >= 0.5 * blob_height[small]) & (blob_width[small] <= 2.0 * blob_height[small])]
        if len(glyph_like):
            text_height = float(np.median(blob_height[glyph_like]))
        tallest_text = min(0.055 * side, 3.4 * text_height)
    is_picture |= alive & (thickness >= 1.3 * text_height)      # bold kanji in a heading run together to about 0.8
    # Above the rule under the title and below the rule over the footer there are no parts, whatever the
    # size of the print: on a short, wide sheet the title's letters are taller than "no text is".
    is_picture &= ~in_zone
    # Long in ink but no taller than print: a pair of glasses, or a line of red print a JPEG has smeared
    # into one blob. The reader settles it (see _panels): what it reads is text, the rest are pictures.
    unsure = is_picture & (blob_height <= 1.8 * text_height) & (thickness < 1.3 * text_height)
    if use_ocr:
        is_picture &= ~unsure
    # An illustration set straight on the paper, without a backdrop of its own: it stands beside the frame of
    # rules, where no panel is, and is far taller than a part.
    if illustration_box is None and len(lines) >= 2:
        left = min(line["start"] if line["horizontal"] else line["at"] for line in lines)
        right = max(line["end"] if line["horizontal"] else line["at"] for line in lines)
        for beside in (is_picture & (boxes[:, 2] < left), is_picture & (boxes[:, 0] > right)):
            if beside.any():
                x0, y0, x1, y1 = _union(boxes[beside])
                if y1 - y0 >= 0.5 * height and x1 - x0 >= 0.08 * width:
                    illustration_box = (max(x0 - 6, 0) + ox, max(y0 - 6, 0) + oy, min(x1 + 6, width) + ox, min(y1 + 6, height) + oy)
                    gone = alive & (boxes[:, 0] >= x0 - 6) & (boxes[:, 2] <= x1 + 6)
                    alive &= ~gone
                    is_picture &= ~gone
                    warn("원화가 따로 깔린 바탕 없이 시트 위에 놓여 있습니다. 선 바깥쪽의 큰 그림을 원화로 보고 파츠에서 뺐습니다.")
                    break
    if text_height < 9.0 or side < 600:
        # (in a small JPEG the haze makes the letters look taller than they are, hence the size as well)
        warn(f"그림이 작습니다 (짧은 변 {side}px, 글자 높이 약 {text_height:.0f}px). 캡션과 메모를 잘못 읽거나 붙어 있는 그림을 하나로 볼 수 있으니 "
             "가능하면 더 큰 원본을 쓰세요.")
    small = np.nonzero(alive & ~is_picture)[0]

    # What a picture encloses, and specks right beside it, belong to it.
    owner = {}
    picture_mask = is_picture[labels]
    if picture_mask.any():
        filled = ndimage.binary_fill_holes(picture_mask)
        nearest = ndimage.distance_transform_edt(~picture_mask, return_distances=True, return_indices=True)
        distance, (near_y, near_x) = nearest
        for i in small:
            x0, y0, x1, y1 = boxes[i]
            inside = filled[y0:y1, x0:x1][labels[y0:y1, x0:x1] == i]
            cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
            tiny = max(x1 - x0, y1 - y0) < 0.5 * text_height
            if inside.mean() > 0.5 or (tiny and distance[y0:y1, x0:x1].min() <= 0.35 * text_height):
                py, px = np.unravel_index(np.argmin(distance[y0:y1, x0:x1]), (y1 - y0, x1 - x0))
                owner[int(i)] = int(labels[near_y[y0 + py, x0 + px], near_x[y0 + py, x0 + px]])
    loose = np.array([i for i in small if int(i) not in owner], dtype=np.int64)

    # Pieces of text lines. First blob to blob, with the reach of the blobs' own height (a dash or a dot
    # counts as tall as the print around it); then piece to piece with the reach of the line's height:
    # Hangul is built of stacked strokes that are each much lower than the line they stand in.
    pieces = []
    if len(loose):
        measured = boxes[loose].astype(np.float32)
        high = measured[:, 3] - measured[:, 1]
        thin = high < 0.5 * text_height
        grow = np.minimum(np.maximum(measured[:, 2] - measured[:, 0], high), 1.2 * text_height)
        middle = (measured[:, 1] + measured[:, 3]) / 2
        measured[thin, 1] = middle[thin] - grow[thin] / 2
        measured[thin, 3] = middle[thin] + grow[thin] / 2
        cell_of = np.array([_cell_at(cells, boxes[i]) for i in loose])
        first = [[int(loose[g]) for g in group]
                 for group in _group_text(measured, np.clip(measured[:, 3] - measured[:, 1], 1, tallest_text), cell_of, 0.25)]
        first_boxes = np.array([_union(boxes[members]) for members in first], dtype=np.float32)
        first_cells = np.array([_cell_at(cells, box) for box in first_boxes])
        for group in _group_text(first_boxes, np.clip(first_boxes[:, 3] - first_boxes[:, 1], 1, tallest_text), first_cells, 0.5):
            members = [m for g in group for m in first[g]]
            box = _union(boxes[members])
            pieces.append({"members": members, "box": box, "cell": _cell_at(cells, box)})
    # A lone blob that is no glyph is a small picture (an earring) or a crumb of one.
    texts = []
    picture_cells = {int(i): _cell_at(cells, boxes[i]) for i in np.nonzero(is_picture)[0]}
    for piece in pieces:
        x0, y0, x1, y1 = piece["box"]
        lone = len(piece["members"]) == 1
        wide = max(x1 - x0, y1 - y0) > 1.6 * text_height and (x1 - x0) > 2.2 * (y1 - y0)     # or a smeared line of print: the reader's call
        outside = (header is not None and y1 <= header + 1) or (footer is not None and y0 >= footer - 1)
        if wide and y1 - y0 <= 1.25 * text_height:
            # ... but not where notes stand: no taller than print and under the (much taller) pictures of its panel
            above = [i for i, cell in picture_cells.items() if cell == piece["cell"] and blob_height[i] >= 3 * (y1 - y0)
                     and boxes[i][0] < x1 + text_height and boxes[i][2] > x0 - text_height]
            if above and all(boxes[i][3] <= y0 + 0.5 * text_height for i in above):
                wide = False
        if lone and not outside and (min(x1 - x0, y1 - y0) > 1.6 * text_height or (wide and not use_ocr)):
            is_picture[piece["members"][0]] = True
        elif max(x1 - x0, y1 - y0) >= 0.45 * text_height:
            texts.append(piece)

    return {"background": background, "sheet_box": sheet_box, "illustration_box": illustration_box, "sheet": sheet, "d": d,
            "weak": weak, "strong": strong, "pure": pure, "noise": noise, "lines": lines, "cells": cells, "labels": labels, "boxes": boxes,
            "areas": areas, "is_picture": is_picture, "owner": owner, "texts": texts, "text_height": text_height,
            "tallest_text": tallest_text, "warnings": warnings, "warn": warn, "offset": (ox, oy), "use_ocr": use_ocr,
            "header": header, "footer": footer, "wall": wall,
            "unsure": set(int(i) for i in np.nonzero(unsure)[0])}


def _rows(pieces: list[dict]) -> list[list[dict]]:
    """Pieces of text -> rows, top to bottom, each row left to right."""
    rows: list[list[dict]] = []
    for piece in sorted(pieces, key=lambda p: (p["box"][1] + p["box"][3]) / 2):
        middle = (piece["box"][1] + piece["box"][3]) / 2
        if rows:
            top = min(p["box"][1] for p in rows[-1])
            bottom = max(p["box"][3] for p in rows[-1])
            if top <= middle <= bottom:
                rows[-1].append(piece)
                continue
        rows.append([piece])
    return [sorted(row, key=lambda p: p["box"][0]) for row in rows]


def _row_box(row: list[dict]) -> tuple:
    return _union([p["box"] for p in row])


def _segments(piece: dict, found: dict) -> list[dict]:
    """A piece of text cut where its ink turns red or stops being red. -> [{"text", "red", "box"}]"""
    sheet, d, strong = found["sheet"], found["d"], found["strong"]
    height = piece["box"][3] - piece["box"][1]
    if piece.get("words"):
        segments = []
        for word in piece["words"]:
            red = _is_red(sheet, d, word["box"], strong, found["background"])
            if segments and segments[-1]["red"] == red:
                segments[-1]["words"].append(word)
            else:
                segments.append({"red": red, "words": [word]})
        # One stray flag inside a run is a misjudged thin character, not a change of ink.
        for index in range(1, len(segments) - 1):
            if len(segments[index]["words"]) == 1 and len(segments[index]["words"][0]["text"]) <= 1:
                segments[index]["red"] = segments[index - 1]["red"]
        merged = []
        for segment in segments:
            if merged and merged[-1]["red"] == segment["red"]:
                merged[-1]["words"] += segment["words"]
            else:
                merged.append(segment)
        return [{"text": _join_words(s["words"], height), "red": s["red"], "box": _union([w["box"] for w in s["words"]])} for s in merged]
    return [{"text": "", "red": red, "box": (x0, piece["box"][1], x1, piece["box"][3])}
            for x0, x1, red in _red_runs(sheet, d, piece["box"], strong, found["background"])]


def _panels(found: dict, log) -> tuple[list[dict], str, dict]:
    """The numbered panels of the sheet with their pictures, captions and notes, and the sheet's title."""
    cells, boxes, texts = found["cells"], found["boxes"], found["texts"]
    text_height, warn = found["text_height"], found["warn"]
    reading = {"ocr": [], "embedded": False}
    all_rows = []
    by_cell: dict[int, list[dict]] = {}
    # What stands above the rule under the title or below the rule over the footer belongs to the sheet as a
    # whole (title, series name, a remark about sizes), never to a panel.
    header, footer = found.get("header"), found.get("footer")
    head_pieces = [p for p in texts if header is not None and p["box"][3] <= header + 1]
    foot_pieces = [p for p in texts if footer is not None and p["box"][1] >= footer - 1]
    outside = {id(p) for p in head_pieces + foot_pieces}
    head_rows, foot_rows = _rows(head_pieces), _rows(foot_pieces)
    all_rows += head_rows + foot_rows
    for piece in texts:
        if id(piece) not in outside:
            by_cell.setdefault(piece["cell"], []).append(piece)
    for cell in by_cell:
        by_cell[cell] = _rows(by_cell[cell])
        all_rows += by_cell[cell]
    if found["use_ocr"]:
        state = _read_text(found["sheet"], found["background"], all_rows, log)
        reading["ocr"] = state["languages"]
        if not state["languages"]:
            warn(f"Windows OCR을 쓸 수 없어 글자를 읽지 못했습니다 ({state['reason']}). 번호는 놓인 순서로, 보는 방향은 캡션의 배치로, 추정 여부는 빨간 글씨로만 판단합니다.")
        elif state["reason"]:
            log(f"  OCR: {state['reason']}")
        if state["languages"] and state.get("missing"):
            names = {"ja": "일본어", "ko": "한국어", "en": "영어"}
            warn(f"Windows OCR에 {', '.join(names.get(l, l) for l in state['missing'])} 언어 팩이 없습니다. 그 언어로 쓴 시트는 이름과 메모를 읽지 못합니다 "
                 "(설정 > 시간 및 언어 > 언어 및 지역 > 언어 추가 에서 설치).")
    else:
        warn("OCR 없이 읽습니다. 번호는 놓인 순서로, 보는 방향은 캡션의 배치로, 추정 여부는 빨간 글씨로만 판단합니다.")
    have_text = bool(reading["ocr"])
    if have_text:
        _choose_readings(all_rows)
    else:
        for row in all_rows:
            for piece in row:
                piece["words"], piece["text"] = [], ""

    if found["use_ocr"]:
        # What no reader makes anything of and is larger than small print is a small pale or thin picture
        # (a little halo, a pair of rimless glasses), not text. A reading counts when two settings agree
        # on it and it has letters in it: a thin curve is read as "ー" or "~" every time.
        sure: dict[int, list[int]] = {}
        for index in np.nonzero(found["is_picture"])[0]:
            sure.setdefault(_cell_at(cells, boxes[index]), []).append(int(index))
        for cell, rows in by_cell.items():
            for row in rows:
                for piece in list(row):
                    readings = [r for language in piece.get("read", {}).values() for r in language]
                    texts = ["".join(w["text"] for w in r) for r in readings]
                    x0, y0, x1, y1 = piece["box"]
                    # ... and two signs are believed only on a piece as narrow as two signs: a pair of bows
                    # comes back as "内内".
                    enough = 2 if x1 - x0 <= 2.8 * (y1 - y0) else 3
                    wordy = [t for t in texts if sum(c.isalnum() and c != "ー" for c in t) >= enough]
                    agreed = max((wordy.count(t) for t in set(wordy)), default=0)
                    if not have_text:
                        if not found["unsure"] & set(piece["members"]):
                            continue
                        agreed = 0          # no reader at all: back to the rule by length
                    # A row of five or more letter-sized blobs is print even when no reader makes sense of it.
                    heights = [boxes[m][3] - boxes[m][1] for m in piece["members"]]
                    lettered = sum(0.5 * text_height <= h <= 1.7 * text_height for h in heights) >= 5 and x1 - x0 >= 3 * (y1 - y0)
                    # So is something no taller than a line of print that lies under the pictures of its panel,
                    # where captions and notes are: 7 px print is read by nobody, and a bow that small is no part.
                    tall = [i for i in sure.get(cell, []) if boxes[i][3] - boxes[i][1] >= 3 * (y1 - y0)]
                    above = [i for i in tall if boxes[i][0] < x1 + text_height and boxes[i][2] > x0 - text_height]
                    if y1 - y0 <= 1.25 * text_height and above and all(boxes[i][3] <= y0 + 0.5 * text_height for i in above):
                        lettered = True
                    if agreed < 2 and not lettered and max(x1 - x0, y1 - y0) >= 1.2 * text_height and _view_of(piece["text"])[0] is None \
                            and not (_heading(piece["text"]) and piece.get("number_votes", 0) >= 2) and not any(s["red"] for s in _segments(dict(piece, words=[]), found)) \
                            and _match_caption(found["sheet"], found["d"], piece["box"], found["strong"], found["background"]) is None:
                        # Blobs of like size are objects of their own (a pair of bows); crumbs go with the largest.
                        members = sorted(piece["members"], key=lambda m: -found["areas"][m])
                        for member in members:
                            if found["areas"][member] >= 0.3 * found["areas"][members[0]]:
                                found["is_picture"][member] = True
                            else:
                                found["owner"][member] = members[0]
                        row.remove(piece)
            by_cell[cell] = [row for row in rows if row]
    pictures_by_cell: dict[int, list[int]] = {}
    for index in np.nonzero(found["is_picture"])[0]:
        if (header is not None and boxes[index][3] <= header + 1) or (footer is not None and boxes[index][1] >= footer - 1):
            continue
        pictures_by_cell.setdefault(_cell_at(cells, boxes[index]), []).append(int(index))

    def row_text(row):
        return " ".join(p["text"] for p in row if p["text"]).strip()

    def row_height(row):
        return max(p["box"][3] - p["box"][1] for p in row)

    # Headings. A cell normally holds one panel and its first row is the heading; a sheet without rules is
    # one big cell, and there the headings are the rows that are numbered and set larger than the notes.
    panels, title_rows = [], []
    for cell in sorted(set(by_cell) | set(pictures_by_cell)):
        rows = by_cell.get(cell, [])
        pictures = pictures_by_cell.get(cell, [])
        heads = []
        for index, row in enumerate(rows):
            if have_text:
                # On a sheet without rules several headings stand on one line: a numbered piece well apart
                # from the one before it begins a heading of its own.
                runs: list[list[dict]] = []
                for piece in sorted(row, key=lambda p: p["box"][0]):
                    apart = not runs or piece["box"][0] - runs[-1][-1]["box"][2] > 1.5 * (piece["box"][3] - piece["box"][1])
                    if apart and (not runs or _heading(piece["text"])):
                        runs.append([piece])
                    else:
                        runs[-1].append(piece)
                for run in runs:
                    parsed = _heading(row_text(run))
                    if parsed and parsed[1] and _view_of(parsed[1])[0] is None and (index == 0 or row_height(run) >= 1.2 * text_height):
                        heads.append((run, parsed))
            elif pictures and (index == 0 or row_height(row) >= 1.3 * text_height) and \
                    any(_row_box(row)[3] <= boxes[p][1] + text_height for p in pictures) and not heads:
                heads.append((row, None))
        if not heads and pictures and rows:
            top = min(boxes[p][1] for p in pictures)
            if _row_box(rows[0])[3] <= top + text_height:      # a heading whose number could not be read
                heads.append((rows[0], None))
        if not heads:
            title_rows += rows
            if pictures:
                found.setdefault("orphans", []).extend(pictures)
            continue
        made = [{"cell": cell, "heading": row, "parsed": parsed, "rows": [], "pictures": []} for row, parsed in heads]
        if len(made) > 1:
            warn(f"선으로 나뉘지 않은 한 칸에서 제목 {len(made)}개를 찾았습니다 ({', '.join(p[0] for _, p in heads if p)}). "
                 "그림과 글을 가장 가까운 제목에 붙였으니 parts_check.jpg 에서 확인하세요.")
        for row, parsed in heads:
            if parsed and re.search(r"\D\s+[\(\[#]?\d{1,2}[\)\].:]?\s*[^\d\s]", parsed[1]):
                warn(f"{parsed[0]} {parsed[1]}: 제목 안에 번호가 하나 더 있습니다. 두 칸이 하나로 읽혔을 수 있습니다.")
        head_ids = {id(piece) for row, _ in heads for piece in row}

        def nearest(box):
            best, best_cost = made[0], float("inf")
            for panel in made:
                hx0, hy0, hx1, hy1 = _row_box(panel["heading"])
                if hy0 > (box[1] + box[3]) / 2:
                    continue
                cost = max(box[1] - hy1, 0) + 1.5 * max(hx0 - box[2], box[0] - hx1, 0)
                if cost < best_cost:
                    best, best_cost = panel, cost
            return best

        for row in rows:
            row = [piece for piece in row if id(piece) not in head_ids]
            if not row:
                continue
            if len(made) == 1:
                made[0]["rows"].append(row)
            else:
                for piece in row:
                    target = nearest(piece["box"])
                    if target["rows"] and _row_box(target["rows"][-1])[1] <= (piece["box"][1] + piece["box"][3]) / 2 <= _row_box(target["rows"][-1])[3]:
                        target["rows"][-1].append(piece)
                    else:
                        target["rows"].append([piece])
        for picture in pictures:
            (made[0] if len(made) == 1 else nearest(boxes[picture]))["pictures"].append(picture)
        panels += made

    # The title: the largest print above the panels (above the rule under the title, when there is one).
    title = ""
    sheet_notes = []
    above = head_rows
    if not above and title_rows and panels:
        first = min(_row_box(panel["heading"])[1] for panel in panels)
        above = [row for row in title_rows if _row_box(row)[3] <= first]
    if above:
        row = max(above, key=row_height)
        tall = row_height(row)
        in_title = [p for p in row if p["box"][3] - p["box"][1] >= 0.7 * tall and p["box"][2] - p["box"][0] > 0.5 * (p["box"][3] - p["box"][1])]
        title = " ".join(p["text"] for p in in_title if p["text"])
        title = re.sub(r"\s+[|Il1ー\-]\s+", " ", title).strip()
        found["title_row"] = in_title or row
        taken = {id(p) for p in in_title}
        for piece in (p for r in head_rows for p in r):
            if id(piece) not in taken and len(piece["text"].strip()) >= 2:
                sheet_notes.append({"text": piece["text"].strip(), "guessed": False, "where": "header", "box": piece["box"]})
    # The footer: remarks about the whole sheet. The sentence that explains the red print is the sheet's
    # legend, not a remark (compose writes its own).
    for piece in (p for r in foot_rows for p in r):
        for segment in _segments(piece, found):
            text = segment["text"].strip()
            if len(text) >= 2 and not segment["red"] and not _has_guess(text):
                sheet_notes.append({"text": text, "guessed": False, "where": "footer", "box": segment["box"]})
            elif text or segment["red"]:
                found.setdefault("legend_boxes", []).append(segment["box"])
    found["sheet_notes"] = sheet_notes
    return panels, title, reading


def _split_pair(found: dict, index: int) -> list[tuple] | None:
    """The boxes of two alike things that came out as ONE blob, joined only by the haze between them.

    A pair of gloves drawn 6 px apart is one blob after shrinking and a JPEG: the paper between them is no
    longer paper. In definite ink they are still two, alike in size and close together. (Two unlike pieces,
    or two that stand far apart - the dark sleeves of a shirt with a pale body - are one thing.)
    """
    x0, y0, x1, y1 = (int(v) for v in found["boxes"][index])
    own = found["labels"][y0:y1, x0:x1] == index
    firm = own & (found["d"][y0:y1, x0:x1] > max(found["strong"], 2.5 * found["weak"]))
    count, _, stats, _ = cv2.connectedComponentsWithStats(firm.astype(np.uint8), connectivity=8)
    if count < 3:
        return None
    large = [stats[i] for i in range(1, count) if stats[i, 4] >= 0.3 * stats[1:, 4].max()]
    if len(large) != 2:
        return None
    a, b = large
    alike = min(a[4], b[4]) >= 0.6 * max(a[4], b[4]) and abs(int(a[2]) - int(b[2])) <= 0.25 * max(a[2], b[2]) and abs(int(a[3]) - int(b[3])) <= 0.25 * max(a[3], b[3])
    gap = max(max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2]), max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3]))
    if not alike or gap > max(8.0, 0.15 * max(a[2], a[3])):
        return None
    return [(x0 + int(s[0]), y0 + int(s[1]), x0 + int(s[0] + s[2]), y0 + int(s[1] + s[3])) for s in sorted((a, b), key=lambda s: s[0])]


def _caption_rest(text: str, rest: str) -> str:
    """What a caption says beyond its view word and the guess mark ("外側面・ヒールの高さは推定" -> "ヒールの高さは推定")."""
    text = unicodedata.normalize("NFKC", text).strip()
    tail = text[len(text) - len(rest):] if rest and len(_plain(text)) == len(text) else rest
    tail = tail.strip(" ・·,:;-–—、。./")
    said = re.sub(r"[\s()\[\]<>・·,.:;~\-]", "", _plain(tail))
    if len(said) < 2 or _only_guess(tail):
        return ""
    return tail


def _picture_rows(objects: list[int], boxes: np.ndarray, texts: list[tuple], text_height: float) -> list[list[int]]:
    """The pictures of a panel as rows, top to bottom, each left to right.

    Pictures that share height stand in one row (a tall sock beside a short one too). A second row begins
    where a picture starts clearly below everything of the row before AND print stands in between (the
    captions of the first row), or the gap is wide: the ring of a garter drawn above its sock, or the loose
    tip of a braid under a wig, is no row of its own.
    """
    rows: list[list[int]] = []
    for o in sorted(objects, key=lambda i: boxes[i][1]):
        if rows:
            bottom = max(boxes[i][3] for i in rows[-1])
            gap = boxes[o][1] - bottom
            between = any(box[1] >= bottom - 0.4 * text_height and box[3] <= boxes[o][1] + 0.4 * text_height for box in texts)
            if gap <= 0.8 * text_height or (gap <= 3.0 * text_height and not between):
                rows[-1].append(o)
                continue
        rows.append([o])
    return [sorted(row, key=lambda i: (boxes[i][0] + boxes[i][2]) / 2) for row in rows]


def _caption_row(row_objects: list[int], text_rows: list[list[dict]], boxes: np.ndarray, text_height: float, exact: bool) -> list[tuple] | None:
    """[(piece, its pictures)] when a row of texts is set out as captions of a row of pictures, else None.

    Captions stand one under (or over) each picture, or each group of pictures: at least two of them, none
    reaching under a picture that is not its own. `exact`: one text per picture (the rule without OCR,
    where nothing else tells a caption from a note).
    """
    for row in text_rows:
        row = sorted(row, key=lambda p: p["box"][0])
        if not (2 <= len(row) <= len(row_objects)) or (exact and len(row) != len(row_objects)):
            continue
        centres = [(p["box"][0] + p["box"][2]) / 2 for p in row]
        chosen = _dp_assign([(boxes[i][0] + boxes[i][2]) / 2 for i in row_objects], centres)
        pairs, fits = [], True
        for index, piece in enumerate(row):
            mine = [o for o, c in zip(row_objects, chosen) if c == index]
            others = [o for o in row_objects if o not in mine]
            fits &= bool(mine) and min(boxes[o][0] for o in mine) - text_height <= centres[index] <= max(boxes[o][2] for o in mine) + text_height
            short = piece["box"][2] - piece["box"][0] <= 9 * (piece["box"][3] - piece["box"][1])
            clear = all(piece["box"][2] <= boxes[o][0] + text_height or piece["box"][0] >= boxes[o][2] - text_height for o in others)
            fits &= short or clear
            pairs.append((piece, mine))
        if fits:
            return pairs
    return None


def _panel_parts(found: dict, panels: list[dict], have_text: bool) -> list[dict]:
    """Panels -> parts: which pictures are which view, what is guessed, how many objects a picture shows."""
    boxes, areas, text_height, warn = found["boxes"], found["areas"], found["text_height"], found["warn"]
    fragments: dict[int, list[int]] = {}
    for child, parent in found["owner"].items():
        fragments.setdefault(parent, []).append(child)
    parts = []
    for panel in panels:
        heading_box = _row_box(panel["heading"])
        heading_text = " ".join(p["text"] for p in panel["heading"] if p["text"]).strip()
        number, name = panel["parsed"] if panel["parsed"] else (None, heading_text)
        label = f"{number} {name}".strip() if number else (name or "번호를 못 읽은 칸")
        objects = sorted(panel["pictures"], key=lambda i: (boxes[i][0] + boxes[i][2]) / 2)
        picture_rows = _picture_rows(objects, boxes, [p["box"] for r in panel["rows"] for p in r], text_height)
        captions, notes, text_boxes, unread = [], [], [], []
        # The row of texts right under (or over) a row of pictures, each with pictures of its own, is the row
        # of captions whatever the reader makes of it (8 px print after a JPEG is read as nonsense or not at all).
        placed: dict[int, tuple] = {}            # id(piece) -> (piece, its pictures)
        row_span = []
        for index, row_objects in enumerate(picture_rows):
            top, bottom = min(boxes[i][1] for i in row_objects), float(np.median([boxes[i][3] for i in row_objects]))
            lowest = max(boxes[i][3] for i in row_objects)
            before = max(boxes[i][3] for i in picture_rows[index - 1]) if index else heading_box[3] - text_height
            after = min(boxes[i][1] for i in picture_rows[index + 1]) if index + 1 < len(picture_rows) else float("inf")
            row_span.append((top, lowest))
            if len(row_objects) < 2:
                continue
            under = [r for r in panel["rows"] if _row_box(r)[1] >= bottom - 0.5 * text_height and _row_box(r)[3] <= after + 0.5 * text_height]
            over = [r for r in panel["rows"] if _row_box(r)[3] <= top + 0.5 * text_height and _row_box(r)[1] >= before - 0.5 * text_height]
            pairs = _caption_row(row_objects, under[:1], boxes, text_height, exact=not have_text) or \
                _caption_row(row_objects, over[-1:], boxes, text_height, exact=True)
            for piece, mine in pairs or []:
                placed[id(piece)] = (piece, mine)
        for row in panel["rows"]:
            for piece in row:
                segments = _segments(piece, found)
                current = None
                before = (len(captions), len(notes))
                short = piece["box"][2] - piece["box"][0] <= 9 * (piece["box"][3] - piece["box"][1])
                shape = None
                if short and not any(_view_of(s["text"])[0] for s in segments if s["text"]):
                    shape = _match_caption(found["sheet"], found["d"], piece["box"], found["strong"], found["background"])
                if shape is not None and have_text:
                    captions.append({"view": shape[0], "guessed": shape[1] or any(s["red"] for s in segments), "text": piece.get("text", ""),
                                     "box": piece["box"], "own": piece["box"], "piece": id(piece)})
                elif have_text:
                    for position, segment in enumerate(segments):
                        text = segment["text"].strip()
                        view, rest = _view_of(text) if text else (None, "")
                        if view:
                            current = {"view": view, "guessed": segment["red"] or _has_guess(rest), "text": text,
                                       "box": piece["box"] if position == 0 else segment["box"], "own": segment["box"], "piece": id(piece)}
                            captions.append(current)
                            more = _caption_rest(text, rest)
                            if more:        # what the caption says besides the side is kept as a note of that view
                                notes.append({"text": more, "guessed": current["guessed"], "box": segment["box"], "caption": current, "from_caption": True})
                        elif current is not None and ((text and _only_guess(text)) or (segment["red"] and position == len(segments) - 1 and
                                                       segment["box"][2] - segment["box"][0] <= 5.5 * (piece["box"][3] - piece["box"][1]))):
                            # "(推定)" behind the view word, also when only its red ink could be made out
                            current["guessed"] = True
                            current["text"] += text
                            current["own"] = _union([current["own"], segment["box"]])
                        elif text:
                            notes.append({"text": text, "guessed": segment["red"] or _has_guess(text), "box": segment["box"],
                                          "caption": current})
                    if id(piece) in placed and len(captions) == before[0]:
                        del notes[before[1]:]
                        # The words of a misread piece say little; its ink says more. All red, or a short red
                        # mark behind the word: a guessed view. A long red run behind black print: the view
                        # was seen, and a note about a guess stands beside its caption.
                        high = piece["box"][3] - piece["box"][1]
                        runs = _red_runs(found["sheet"], found["d"], piece["box"], found["strong"], found["background"])
                        marks = [(start, end) for start, end, red in runs if red]
                        whole = bool(marks) and (all(red for _, _, red in runs) or all(end - start <= 5.5 * high for start, end in marks))
                        x0, y0, x1, y1 = piece["box"]
                        black = [(start, end) for start, end, red in runs if not red]
                        own = piece["box"] if whole or not marks or not black else (x0 + min(s for s, _ in black), y0, x0 + max(e for _, e in black), y1)
                        captions.append({"view": None, "guessed": whole, "text": "", "box": piece["box"], "own": own, "piece": id(piece)})
                        if marks and not whole:
                            notes.append({"text": " ".join(s["text"].strip() for s in segments if s["red"]).strip(), "guessed": True,
                                          "box": (x0 + min(s for s, _ in marks), y0, x0 + max(e for _, e in marks), y1), "caption": None})
                        warn(f"{label}: 캡션 하나를 읽지 못해 놓인 순서로 방향을 정했습니다. parts_check.jpg 에서 확인하세요.")
                    elif not piece["words"]:
                        unread.append((piece, row, any(s["red"] for s in segments)))
                else:
                    piece["segments"], piece["shape"] = segments, shape
                text_boxes.append(piece["box"])
        # What the reader could not read. A short piece on the line of captions that were read is a caption
        # too (its view is settled below, by its place in the row); red print elsewhere is a note about a guess.
        for piece, row, red in unread:
            beside = [c for c in captions if any(c["box"] == p["box"] for p in row)]
            short = piece["box"][2] - piece["box"][0] <= 8 * (piece["box"][3] - piece["box"][1])
            if beside and short and len(captions) < len(objects):
                captions.append({"view": None, "guessed": red, "text": "", "box": piece["box"], "own": piece["box"], "piece": id(piece)})
                warn(f"{label}: 캡션 하나를 읽지 못해 놓인 순서로 방향을 정했습니다. parts_check.jpg 에서 확인하세요.")
            elif red:
                notes.append({"text": "", "guessed": True, "box": piece["box"], "caption": None})
        if not objects:
            warn(f"{label}: 제목은 있지만 그림을 찾지 못해 뺐습니다.")
            continue
        if len(picture_rows) > 1:
            warn(f"{label}: 그림이 {len(picture_rows)}줄로 놓여 있습니다. 줄마다 캡션을 맞췄으니 parts_check.jpg 에서 확인하세요.")
        groups: list[dict] = []

        def add(caption, members):
            groups.append({"view": caption["view"], "guessed": caption["guessed"], "caption": caption["text"], "objects": members,
                           "caption_box": caption["own"]})

        if have_text and captions:
            # Each caption goes to the row of pictures it stands under (over, on a sheet that writes its
            # captions above), then to the pictures above it in that row.
            def middle(caption):
                return (caption["box"][1] + caption["box"][3]) / 2
            first_top = row_span[0][0]
            above = sum(middle(c) <= first_top for c in captions) > sum(middle(c) >= row_span[-1][1] for c in captions)
            by_row: dict[int, list[dict]] = {}
            for caption in captions:
                if caption.get("piece") in placed:
                    owner_row = next(i for i, row_objects in enumerate(picture_rows) if placed[caption["piece"]][1][0] in row_objects)
                elif above:
                    owner_row = next((i for i, (top, _) in enumerate(row_span) if middle(caption) <= top + 0.5 * text_height), len(row_span) - 1)
                else:
                    owner_row = next((i for i in range(len(row_span) - 1, -1, -1) if middle(caption) >= row_span[i][1] - 0.5 * text_height), None)
                    if owner_row is None:       # beside the pictures: the row it is level with
                        owner_row = min(range(len(row_span)), key=lambda i: abs(middle(caption) - (row_span[i][0] + row_span[i][1]) / 2))
                by_row.setdefault(owner_row, []).append(caption)
            for index, row_objects in enumerate(picture_rows):
                mine = sorted(by_row.get(index, []), key=lambda c: (c["box"][0] + c["box"][2]) / 2)
                if not mine:
                    # a row without a caption of its own: one more picture of the part, its side unknown
                    add({"view": None if by_row else "front", "guessed": False, "text": "", "own": None}, row_objects)
                    if by_row:
                        warn(f"{label}: 캡션이 없는 그림 줄이 있습니다. 방향을 놓인 순서로 정했으니 확인하세요.")
                    continue
                centres = [(c["box"][0] + c["box"][2]) / 2 for c in mine]
                object_x = [(boxes[i][0] + boxes[i][2]) / 2 for i in row_objects]
                if len(row_objects) >= len(mine):
                    chosen = _dp_assign(object_x, centres)
                else:
                    chosen = [int(np.argmin([abs(x - c) for c in centres])) for x in object_x]
                    warn(f"{label}: 캡션({len(mine)}개)이 그림({len(row_objects)}개)보다 많습니다. 붙어 있는 그림이 하나로 읽혔을 수 있습니다.")
                for position, caption in enumerate(mine):
                    members = [o for o, c in zip(row_objects, chosen) if c == position]
                    if members:
                        add(caption, members)
        elif not have_text:
            # Without words: a row of texts under (or over) the pictures, one for each, are their captions.
            # A caption whose shape is that of a known word says which view it is; the others take the
            # usual order.
            used = set()
            for row_objects in picture_rows:
                pairs = [placed[key] for key in placed if placed[key][1][0] in row_objects]
                if not pairs:
                    continue
                for piece, mine in sorted(pairs, key=lambda pair: pair[0]["box"][0]):
                    segments = piece["segments"]
                    high = piece["box"][3] - piece["box"][1]
                    marks = [s for s in segments if s["red"]]
                    whole = bool(marks) and (len(segments) == 1 or all(s["box"][2] - s["box"][0] <= 5.5 * high for s in marks))
                    shape = piece.get("shape")
                    add({"view": shape[0] if shape else None, "guessed": whole or bool(shape and shape[1]), "text": "", "own": piece["box"]}, mine)
                    used.update(mine)
                    if marks and not whole:
                        notes.append({"text": "", "guessed": True, "box": marks[0]["box"], "caption": None})
                    piece["segments"] = []
            # A picture alone in its row, among several rows, with a short text right under it: one more view.
            alone = {}
            if len(picture_rows) > 1:
                for index, row_objects in enumerate(picture_rows):
                    if len(row_objects) != 1 or row_objects[0] in used:
                        continue
                    box = boxes[row_objects[0]]
                    limit = boxes[picture_rows[index + 1][0]][1] if index + 1 < len(picture_rows) else float("inf")
                    under = [piece for r in panel["rows"] for piece in r
                             if box[3] - 0.5 * text_height <= piece["box"][1] and piece["box"][3] <= limit + 0.5 * text_height
                             and piece["box"][0] < box[2] + text_height and piece["box"][2] > box[0] - text_height and piece.get("segments")]
                    under.sort(key=lambda piece: piece["box"][1])
                    if under and under[0]["box"][2] - under[0]["box"][0] <= 9 * (under[0]["box"][3] - under[0]["box"][1]):
                        alone[index] = under[0]
            shaped = [piece for r in panel["rows"] for piece in r if piece.get("shape") and piece.get("segments")]
            if groups or (alone and len(alone) == len(picture_rows)):
                for index, row_objects in enumerate(picture_rows):
                    rest = [o for o in row_objects if o not in used]
                    if not rest:
                        continue
                    piece = alone.get(index)
                    if piece is not None:
                        shape = piece.get("shape")
                        add({"view": shape[0] if shape else None, "guessed": all(s["red"] for s in piece["segments"]) or bool(shape and shape[1]),
                             "text": "", "own": piece["box"]}, rest)
                        piece["segments"] = []
                    else:
                        add({"view": None, "guessed": False, "text": "", "own": None}, rest)
                # views in the order they stand on the sheet, row by row
                groups.sort(key=lambda g: (next(i for i, row_objects in enumerate(picture_rows) if g["objects"][0] in row_objects),
                                           boxes[g["objects"][0]][0]))
            elif len(shaped) == 1 and len(picture_rows) == 1:
                piece = shaped[0]
                add({"view": piece["shape"][0], "guessed": piece["shape"][1] or all(s["red"] for s in piece["segments"]), "text": "", "own": piece["box"]}, objects)
                piece["segments"] = []
        if not have_text:
            for row in panel["rows"]:
                for piece in row:
                    if piece.get("segments"):
                        notes.append({"text": "", "guessed": any(s["red"] for s in piece["segments"]), "box": piece["box"], "caption": None})
        if not groups:
            groups.append({"view": "front", "guessed": False, "caption": "", "objects": objects, "caption_box": None})
        views = []
        taken: set[str] = set()
        named = {g["view"] for g in groups if g["view"]}
        for group in groups:
            if group["view"] is None:           # an unread caption: the first usual view no other caption names
                group["view"] = next((v for v in VIEWS if v not in named), "other")
                named.add(group["view"])
            name_of_view = _view_name(group["view"], taken)
            taken.add(name_of_view)
            biggest = max((boxes[o][2] - boxes[o][0]) * (boxes[o][3] - boxes[o][1]) for o in group["objects"])
            whole_objects = [o for o in group["objects"] if (boxes[o][2] - boxes[o][0]) * (boxes[o][3] - boxes[o][1]) >= 0.3 * biggest]
            members = list(group["objects"])
            for o in group["objects"]:
                members += fragments.get(o, [])
            things = []
            for o in sorted(whole_objects, key=lambda i: boxes[i][0]):
                things += _split_pair(found, o) or [tuple(int(v) for v in boxes[o])]
            views.append({"view": name_of_view, "guessed": bool(group["guessed"]), "count": len(things), "caption": group["caption"],
                          "members": members, "box": _union([boxes[m] for m in members]), "caption_box": group["caption_box"], "objects": things})
        for note in notes:
            caption = note.pop("caption", None)
            if caption is not None:
                for view, group in zip(views, groups):
                    if group["caption_box"] is caption["own"]:
                        note["view"] = view["view"]
        notes.sort(key=lambda n: (n["box"][1], n["box"][0]))
        parts.append({"number": number, "name": name, "heading_box": heading_box, "views": views, "notes": notes,
                      "cell": panel["cell"], "text_boxes": text_boxes, "picture_rows": len(picture_rows)})
    return parts


# ---------------------------------------------------------------------------------------------------------
# Letters (for the check picture and the composed sheet)

_FONT_FOLDER = Path(r"C:\Windows\Fonts")
# Malgun Gothic first (the user reads Korean); it lacks many Japanese kanji, so a Japanese face stands behind
# it and takes the characters Malgun has no glyph for. Names on a sheet stay as their author wrote them.
_FONT_FILES = {False: ("malgun.ttf", "YuGothM.ttc", "meiryo.ttc", "msgothic.ttc", "gulim.ttc", "seguisym.ttf", "arial.ttf"),
               True: ("malgunbd.ttf", "YuGothB.ttc", "meiryob.ttc", "msgothic.ttc", "gulim.ttc", "seguisym.ttf", "arialbd.ttf")}
_fonts: dict = {}
_glyphs: dict = {}


class _Chain(list):
    """Fonts in the order they are tried; `kana` is the same set with the Japanese faces first."""
    kana: "list" = None


def _font_chain(size: int, bold: bool = False) -> list:
    key = (int(size), bool(bold))
    if key not in _fonts:
        korean, japanese = [], []
        for name in _FONT_FILES[bool(bold)]:
            path = _FONT_FOLDER / name
            if path.is_file():
                try:
                    font = ImageFont.truetype(str(path), int(size))
                except OSError:
                    continue
                korean.append(font)
                (japanese if name.lower().startswith(("yugoth", "meiryo", "msgothic")) else korean[:0]).append(font)
        if not korean:
            korean.append(ImageFont.load_default(int(size)))    # no Korean in it; better than no sheet at all
        chain = _Chain(korean)
        # Malgun has kana, but set wide apart and beside kanji from another face; a Japanese text reads
        # better all in one Japanese face.
        chain.kana = japanese + [f for f in korean if f not in japanese]
        _fonts[key] = chain
    return _fonts[key]


def _has_glyph(font, char: str) -> bool:
    """Whether a font draws a character itself (and not its 'missing' box)."""
    key = (id(font), char)
    if key not in _glyphs:
        if char.isspace():
            _glyphs[key] = True
        else:
            try:
                missing, mask = font.getmask("\uffff"), font.getmask(char)
                _glyphs[key] = not (mask.size == missing.size and bytes(mask) == bytes(missing))
            except Exception:
                _glyphs[key] = True
    return _glyphs[key]


def _text_runs(text: str, chain: list) -> list[tuple]:
    """A text as runs of (font, characters): each character in the first font of the chain that has it."""
    if re.search("[\u3040-\u30ff]", text) and getattr(chain, "kana", None):
        chain = chain.kana
    runs: list[list] = []
    for char in text:
        font = next((f for f in chain if _has_glyph(f, char)), chain[0])
        if runs and runs[-1][0] is font:
            runs[-1][1] += char
        else:
            runs.append([font, char])
    return [(font, part) for font, part in runs]


def _text_width(text: str, chain: list) -> int:
    return int(round(sum(font.getlength(part) for font, part in _text_runs(text, chain))))


def _draw_text(draw: ImageDraw.ImageDraw, x: float, baseline: float, text: str, chain: list, fill) -> int:
    """Text on a baseline, left edge at x. -> its width"""
    start = x
    for font, part in _text_runs(text, chain):
        draw.text((x, baseline), part, font=font, fill=fill, anchor="ls")
        x += font.getlength(part)
    return int(round(x - start))


def _wrap(text: str, chain: list, width: int) -> list[str]:
    """A text broken to a width: at spaces where there are any, otherwise anywhere (Japanese has none)."""
    lines, line = [], ""
    for token in re.findall(r"\s+|[A-Za-z0-9\uac00-\ud7a3]+|.", text):
        if _text_width(line + token, chain) <= width or not line.strip():
            line += token
            while _text_width(line, chain) > width and len(line) > 1:      # one word wider than the line
                cut = len(line) - 1
                while cut > 1 and _text_width(line[:cut], chain) > width:
                    cut -= 1
                lines.append(line[:cut])
                line = line[cut:]
        else:
            lines.append(line.rstrip())
            line = token.lstrip()
    if line.strip():
        lines.append(line.rstrip())
    return lines or [""]


def _fit_text(text: str, size: int, bold: bool, width: int, smallest: float = 0.72, lines: int = 2) -> tuple[list[str], list]:
    """A heading made to fit a width: smaller print first, then two lines, then cut short with an ellipsis."""
    chain = _font_chain(size, bold)
    if _text_width(text, chain) <= width:
        return [text], chain
    small = _font_chain(max(int(size * smallest), 8), bold)
    for step in range(int(size) - 1, max(int(size * smallest), 8) - 1, -1):
        chain = _font_chain(step, bold)
        if _text_width(text, chain) <= width:
            return [text], chain
    wrapped = _wrap(text, small, width)
    if len(wrapped) > lines:
        wrapped = wrapped[:lines]
        while len(wrapped[-1]) > 1 and _text_width(wrapped[-1] + "…", small) > width:
            wrapped[-1] = wrapped[-1][:-1]
        wrapped[-1] += "…"
    return wrapped, small


# ---------------------------------------------------------------------------------------------------------
# Captions by their shape

# Captions are a handful of words ("정면", "側面（推定）", "back"). Windows reads long lines well but drops
# or garbles two-syllable words standing alone, Korean ones above all ("측면" came back as "스며"). So a
# short piece of text the reader made nothing of is also compared, as a shape, with these words set in the
# fonts a sheet is likely to use. It only ever answers when one word fits clearly better than the others;
# print in an unknown face simply gets no answer. It is also how views get names when there is no OCR.
_SHAPE_FONTS = {"ko": ("malgun.ttf", "malgunbd.ttf", "gulim.ttc"), "ja": ("YuGothM.ttc", "YuGothB.ttc", "meiryo.ttc", "meiryob.ttc", "msgothic.ttc"),
                "en": ("malgun.ttf", "malgunbd.ttf", "arial.ttf", "YuGothM.ttc", "meiryo.ttc")}
_SHAPE_MARKS = {"ko": ("(추정)", " (추정)"), "ja": ("（推定）", "(推定)"), "en": (" (guess)", " (guessed)")}
_shapes: list | None = None


def _caption_shapes() -> list:
    """[(view, guessed, width / height, mask 32 high)] of every caption word in every likely font."""
    global _shapes
    if _shapes is None:
        _shapes = []
        for view, words in _VIEW_WORDS:
            for word in words:
                script = "ko" if re.search("[\uac00-\ud7a3]", word) else "ja" if re.search("[\u3040-\u30ff\u4e00-\u9fff]", word) else "en"
                for file in _SHAPE_FONTS[script]:
                    if not (_FONT_FOLDER / file).is_file():
                        continue
                    font = ImageFont.truetype(str(_FONT_FOLDER / file), 48)
                    for mark in ("",) + _SHAPE_MARKS[script]:
                        canvas = Image.new("L", (int(font.getlength(word + mark)) + 40, 120), 0)
                        ImageDraw.Draw(canvas).text((20, 30), word + mark, font=font, fill=255)
                        box = canvas.getbbox()
                        if not box:
                            continue
                        glyphs = canvas.crop(box)
                        wide = max(int(round(32 * glyphs.width / glyphs.height)), 4)
                        _shapes.append((view, bool(mark), glyphs.width / glyphs.height,
                                        np.asarray(glyphs.resize((wide, 32), Image.BILINEAR), np.float32) / 255.0))
    return _shapes


def _match_caption(rgb: np.ndarray, difference: np.ndarray, box, strong: float, background: np.ndarray,
                   detail: bool = False) -> tuple[str, bool, float] | None:
    """(view, marked as guessed, score) when a piece of text has the shape of a caption word, else None.

    When the piece ends in red print ("후면" + "(추정)" in red) only the part before it is compared: the
    mark is the same in every caption and would drown the one syllable that tells the captions apart.
    """
    x0, y0, x1, y1 = (int(v) for v in box)
    runs = _red_runs(rgb, difference, box, strong, background)
    marked = False
    if len(runs) >= 2 and not runs[0][2] and runs[1][2]:
        x1, marked = runs[0][1], True
    d = difference[max(y0 - 1, 0):y1 + 1, max(x0 - 1, 0):x1 + 1]
    ys, xs = np.nonzero(d > strong)
    if len(xs) < 8:
        return None
    d = d[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    soft = np.clip(d / max(0.7 * float(np.percentile(d, 97)), 1.0), 0.0, 1.0).astype(np.float32)
    aspect = soft.shape[1] / soft.shape[0]
    best: dict[tuple, float] = {}
    for view, guessed, shape_aspect, mask in _caption_shapes():
        if abs(np.log(aspect / shape_aspect)) > 0.16 or (marked and guessed):
            continue
        mine = cv2.resize(soft, (mask.shape[1], 32), interpolation=cv2.INTER_AREA if soft.shape[0] > 32 else cv2.INTER_LINEAR)
        mine = cv2.GaussianBlur(mine, (0, 0), 1.2)
        # a few pixels of play: the two boxes are never cut at exactly the same place
        field = cv2.copyMakeBorder(cv2.GaussianBlur(mask, (0, 0), 1.2), 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
        score = float(cv2.matchTemplate(field, mine, cv2.TM_CCORR_NORMED).max())
        if score > best.get((view, guessed), 0.0):
            best[(view, guessed)] = score
    if not best:
        return None
    (view, guessed), score = max(best.items(), key=lambda item: item[1])
    rival = max((value for (other, _), value in best.items() if other != view), default=0.0)
    if detail:
        return view, guessed or marked, score, rival
    if score >= 0.88 and score - rival >= 0.045:     # measured: captions 0.92..0.98 with 0.05..0.3 to spare, notes at most 0.82
        return view, guessed or marked, score
    return None


# ---------------------------------------------------------------------------------------------------------
# A composed sheet carries its own content


def _png_text(path: Path, key: str) -> str | None:
    """The text chunk `key` of a PNG file, read chunk by chunk (PIL refuses large compressed text)."""
    try:
        with open(path, "rb") as handle:
            if handle.read(8) != b"\x89PNG\r\n\x1a\n":
                return None
            while True:
                head = handle.read(8)
                if len(head) < 8:
                    return None
                length, kind = struct.unpack(">I4s", head)
                if kind not in (b"tEXt", b"zTXt", b"iTXt"):
                    if kind == b"IEND":
                        return None
                    handle.seek(length + 4, 1)
                    continue
                data = handle.read(length)
                handle.seek(4, 1)
                name, _, rest = data.partition(b"\0")
                if name.decode("latin-1") != key:
                    continue
                if kind == b"tEXt":
                    return rest.decode("latin-1")
                if kind == b"zTXt":
                    return zlib.decompress(rest[1:]).decode("latin-1")
                packed = rest[0] == 1
                rest = rest[2:]
                _, _, rest = rest.partition(b"\0")      # language tag
                _, _, rest = rest.partition(b"\0")      # translated keyword
                return (zlib.decompress(rest) if packed else rest).decode("utf-8")
    except (OSError, zlib.error, struct.error, IndexError, UnicodeDecodeError):
        return None


def _slug(number: str, slug: str, taken: set) -> str:
    folder, extra = f"{number}_{slug}", 1
    while folder in taken:
        extra += 1
        folder = f"{number}_{slug}_{extra}"
    taken.add(folder)
    return folder


def _label(draw, x, y, text, chain, fill, ink=(255, 255, 255)):
    """A small filled tag with text, top-left at (x, y)."""
    width = _text_width(text, chain)
    size = chain[0].size
    draw.rectangle([x, y, x + width + 8, y + size + 6], fill=fill)
    _draw_text(draw, x + 4, y + size + 1, text, chain, ink)
    return width + 8


def _draw_check(picture: Image.Image, data: dict, marks: dict, path: Path) -> None:
    """parts_check.jpg: the picture that was read with everything found drawn on it.

    marks: {"panels": {id: box}, "headings": {id: box}, "texts": [(box, kind)], "reference": box | None}
    Boxes of pictures come from parts.json itself ("box" of each view), so the check shows what was saved.
    The legend stands on a strip added below the picture: laid over it, it hid the sheet's own footer.
    """
    scale = max(1.0, min(2.0, 3000 / picture.width))
    shown = picture.convert("RGB").resize((int(picture.width * scale), int(picture.height * scale)), Image.LANCZOS)
    small = _font_chain(max(int(shown.height * 0.014), 15), True)
    warnings = data.get("reading", {}).get("warnings", [])
    strip = (small[0].size + 14) * (2 if warnings else 1)
    canvas = Image.new("RGB", (shown.width, shown.height + strip), (20, 20, 30))
    canvas.paste(shown, (0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")

    def scaled(box, grow=0):
        return [box[0] * scale - grow, box[1] * scale - grow, box[2] * scale + grow, box[3] * scale + grow]

    if marks.get("reference"):
        draw.rectangle(scaled(marks["reference"], -3), outline=(0, 200, 230, 255), width=4)
        _label(draw, marks["reference"][0] * scale + 6, marks["reference"][1] * scale + 6, "원화 (reference.png)", small, (0, 150, 180, 255))
    for box in marks.get("panels", {}).values():
        draw.rectangle(scaled(box, -3), outline=(90, 110, 255, 150), width=3)
    for box, kind in marks.get("texts", []):
        colour = {"caption": (255, 140, 0, 255), "note": (150, 150, 150, 255), "guess": (230, 30, 60, 255), "unread": (120, 120, 120, 120),
                  "title": (150, 80, 200, 255), "sheet": (0, 150, 180, 255), "legend": (120, 120, 120, 160)}[kind]
        draw.rectangle(scaled(box, 3), outline=colour, width=2)
    for part in data["parts"]:
        heading = marks.get("headings", {}).get(part["id"])
        if heading:
            draw.rectangle(scaled(heading, 4), outline=(150, 80, 200, 255), width=3)
            _label(draw, heading[0] * scale - 4, heading[1] * scale - small[0].size - 11, f"{part['id']} {part['name_ko']} [{part['kind']}]", small, (150, 80, 200, 235))
        for name, view in part["views"].items():
            box = view.get("box")
            if not box:
                continue
            colour = (225, 30, 60) if view["guessed"] else (0, 150, 60)
            draw.rectangle(scaled(box, 2), outline=colour + (255,), width=4)
            text = f"{part['id']} {name}" + (f" ×{view['count']}" if view["count"] != 1 else "") + (" 추정" if view["guessed"] else "") + \
                (" 안쪽 채움" if view.get("holes") == "kept" else "")
            _label(draw, box[0] * scale, box[1] * scale, text, small, colour + (235,))
    legend = "초록: 본 그림 · 빨강: 추정 그림 · ×2: 한 그림에 물체 2개 · 주황: 방향 캡션 · 빨간 글상자: 추정 메모 · 보라: 제목 · 청록: 시트 전체 메모"
    reading = data.get("reading", {})
    legend += "  |  " + ("시트에 저장된 정보로 읽음" if reading.get("embedded") else
                         ("OCR: " + ", ".join(reading.get("ocr", [])) if reading.get("ocr") else "OCR 없음 (배치와 색으로만 판단)"))
    _draw_text(draw, 10, shown.height + small[0].size + 4, legend, small, (255, 255, 255))
    if warnings:
        _draw_text(draw, 10, shown.height + 2 * small[0].size + 16, f"확인이 필요한 곳 {len(warnings)}군데 — parts.json 의 reading.warnings 를 보세요", small, (255, 190, 80))
    canvas.save(path, quality=90)


# ---------------------------------------------------------------------------------------------------------
# read_sheet


def read_sheet(picture, sheet_folder, log=print, use_embedded: bool = True, use_ocr: bool = True, holes: dict | None = None) -> Path:
    """A breakdown sheet picture -> <sheet folder>\\parts (parts.json, the cut-outs, parts_check.jpg).

    A sheet made by `compose` says itself what it holds (a text chunk in the PNG) and is taken at its word
    as long as the picture is still the one it was written for. Any other picture (a sheet from another
    tool, a JPEG or a screenshot of ours) is read by looking: paper colour, illustration block, separator
    rules, blobs, text (Windows OCR), and from those the panels.
    `use_embedded=False` and `use_ocr=False` are there to test the harder ways. `holes`: {part id: "kept" |
    "open"} overrules, for those parts, whether paper-white areas a picture encloses belong to it (see `_cut`).
    An existing parts folder is moved aside (parts_old_<time>), not overwritten.
    """
    path = Path(picture)
    if not path.is_file():
        raise RuntimeError(f"그림 파일이 없습니다: {path}")
    try:
        image = Image.open(path)
        image.load()
    except Exception as error:
        raise RuntimeError(f"그림을 열 수 없습니다: {path} ({error})") from None
    if use_embedded and path.suffix.lower() == ".png":
        text = _png_text(path, CHUNK_KEY)
        if text:
            try:
                plan = _check_embedded(image, json.loads(text))
            except (KeyError, ValueError, TypeError, OSError, IndexError, AttributeError, zlib.error) as error:
                log(f"  ! 시트에 저장된 정보를 쓸 수 없어 그림으로 읽습니다 ({error})")
            else:
                return _read_embedded(image, plan, path, sheet_folder, log)
    if image.mode in ("RGBA", "LA", "P"):
        flat = Image.new("RGB", image.size, (255, 255, 255))
        flat.paste(image.convert("RGBA"), (0, 0), image.convert("RGBA"))
        image = flat
    image = image.convert("RGB")
    rgb = np.asarray(image)
    log(f"분해도 읽기: {path.name} ({image.width}×{image.height})")
    found = _analyse(rgb, log, use_ocr=use_ocr)
    panels, title, reading = _panels(found, log)
    have_text = bool(reading["ocr"])
    raw = _panel_parts(found, panels, have_text)
    if not raw:
        raise RuntimeError("분해도에서 파츠를 하나도 찾지 못했습니다. 번호가 붙은 칸마다 파츠 그림이 밝은 단색 바탕 위에 따로 놓여 있어야 합니다.")
    ox, oy = found["offset"]
    warn = found["warn"]

    def moved(box):
        return [int(box[0] + ox), int(box[1] + oy), int(box[2] + ox), int(box[3] + oy)]

    # Numbers: as read; panels whose number could not be read take the numbers nobody has, in reading order.
    cells = found["cells"]
    order = sorted(range(len(raw)), key=lambda i: (round(raw[i]["heading_box"][1] / (3 * found["text_height"])), raw[i]["heading_box"][0]))
    used = {p["number"] for p in raw if p["number"]}
    free = (f"{n:02d}" for n in range(1, 200) if f"{n:02d}" not in used)
    seen: set[str] = set()
    for index in order:
        part = raw[index]
        if not part["number"]:
            part["number"] = next(free)
            if have_text:
                warn(f"{part['number']} {part['name']}: 번호를 읽지 못해 빈 번호를 붙였습니다.")
        if part["number"] in seen:
            other = part["number"]
            part["number"] = next(free)
            warn(f"번호 {other} 이 두 번 읽혔습니다. 뒤의 것을 {part['number']} 로 바꿨습니다.")
        seen.add(part["number"])
    raw.sort(key=lambda p: p["number"])

    folder, _ = _fresh(sheet_folder, log)
    data = {"version": VERSION, "title": title, "source": {"kind": "sheet", "file": path.name}, "scale_basis": "sheet", "parts": []}
    marks = {"panels": {}, "headings": {}, "texts": [], "reference": None}
    taken: set[str] = set()
    ids = {p["number"] for p in raw}
    placed = []            # (part id, view name, box in the sheet) for the checks below
    for part in raw:
        known = classify_name(part["name"]) if part["name"] else {"kind": "other", "name_ko": "", "slug": "part", "place": "unknown"}
        entry = {"id": part["number"], "folder": _slug(part["number"], known["slug"], taken), "name": part["name"] or f"파츠 {part['number']}",
                 "name_ko": known["name_ko"] or f"파츠 {part['number']}", "kind": known["kind"], "place": known["place"], "views": {},
                 "notes": [], "refs": [], "scale": 1.0, "use": True}
        target = folder / entry["folder"]
        target.mkdir(parents=True, exist_ok=True)
        for view in part["views"]:
            cut = _cut(found["sheet"], found["d"], found["labels"], view["members"], found["background"], found["weak"], found["strong"], found["pure"],
                       wide=max(2.5, 0.0035 * min(found["d"].shape)), holes_as=(holes or {}).get(entry["id"]))
            if cut is None:
                continue
            cut_image, box, state = cut
            cut_image.save(target / f"{view['view']}.png")
            saved = {"file": f"{view['view']}.png", "guessed": view["guessed"], "count": view["count"],
                     "caption": view["caption"], "box": moved(box), "size": [cut_image.width, cut_image.height]}
            if view["count"] > 1:
                # where each object of a pair lies in the picture file: the next step need not look again
                edge = (cut_image.width - (box[2] - box[0])) // 2
                saved["objects"] = [[int(o[0] - box[0] + edge), int(o[1] - box[1] + edge), int(o[2] - box[0] + edge), int(o[3] - box[1] + edge)]
                                    for o in view["objects"]]
            if state["holes"]:
                saved["holes"] = state["holes"]
                forced = (holes or {}).get(entry["id"])
                if state["holes"] == "kept" and not forced:
                    warn(f"{entry['id']} {entry['name']} ({view['view']}): 선으로만 그린 흰 옷으로 보고 안쪽을 채웠습니다 (바탕색 부분이 {state['share'] * 100:.0f}%). "
                         f"고리처럼 안이 뚫린 물건이면 --open {entry['id']} 를 붙여 다시 읽으세요.")
                elif state["holes"] == "open" and not forced and state["share"] >= 0.42:
                    warn(f"{entry['id']} {entry['name']} ({view['view']}): 안쪽의 바탕색 부분({state['share'] * 100:.0f}%)을 뚫린 곳으로 보고 투명하게 했습니다. "
                         f"흰 천이라면 --fill {entry['id']} 를 붙여 다시 읽으세요.")
            entry["views"][view["view"]] = saved
            placed.append((entry["id"], view["view"], box))
            if view["count"] > 2:
                warn(f"{entry['id']} {entry['name']} ({view['view']}): 한 그림에 물체가 {view['count']}개로 읽혔습니다. 여러 방향의 그림이 하나로 묶였을 수 있습니다.")
            if view["caption_box"] is not None:
                marks["texts"].append((moved(view["caption_box"]), "caption"))
        for note in part["notes"]:
            saved = {"text": note["text"], "guessed": bool(note["guessed"])}
            if note.get("view"):
                saved["view"] = note["view"]
            entry["notes"].append(saved)
            if not note.get("from_caption"):
                marks["texts"].append((moved(note["box"]), "guess" if note["guessed"] else "note"))
            for other in re.findall(r"(?<!\d)(\d{2})(?!\d)", unicodedata.normalize("NFKC", note["text"])):
                if other in ids and other != entry["id"] and other not in entry["refs"]:
                    entry["refs"].append(other)
        if not entry["views"]:
            shutil.rmtree(target, ignore_errors=True)
            continue
        data["parts"].append(entry)
        ys, xs = np.nonzero(cells == part["cell"])
        if len(xs):
            marks["panels"][entry["id"]] = moved((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        marks["headings"][entry["id"]] = moved(part["heading_box"])
    # A part without a place of its own sits where the part it is fastened to sits.
    places = {p["id"]: p["place"] for p in data["parts"]}
    for entry in data["parts"]:
        if entry["place"] == "unknown":
            for other in entry["refs"]:
                if places.get(other, "unknown") != "unknown":
                    entry["place"] = places[other]
                    break
    # Things a right reading does not show. None of them stops the reading; each says where to look.
    sheet_area = float(found["d"].shape[0] * found["d"].shape[1])
    wall = found["wall"]
    for number, name, box in placed:
        x0, y0, x1, y1 = (int(v) for v in box)
        if (x1 - x0) * (y1 - y0) > sheet_area / 3.0:
            warn(f"{number} ({name}): 그림 하나가 시트의 3분의 1보다 큽니다. 테두리나 원화가 파츠 그림에 섞였을 수 있습니다.")
        if wall[max(y0 - 1, 0):y1 + 1, max(x0 - 1, 0):x1 + 1].any():
            warn(f"{number} ({name}): 그림이 칸을 나누는 선에 닿아 있습니다. 선에 걸친 그림은 잘리거나 옆 칸으로 넘어갔을 수 있습니다.")
    for index, (number, name, a) in enumerate(placed):
        for other, other_name, b in placed[index + 1:]:
            if other == number:
                continue
            shared = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
            if shared > 0.2 * min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])):
                warn(f"{number} ({name}) 와 {other} ({other_name}) 의 그림이 겹칩니다. 칸이 제대로 나뉘지 않았을 수 있습니다.")
    unknown = sum(p["kind"] == "other" for p in data["parts"])
    if have_text and len(data["parts"]) >= 3 and unknown >= 0.6 * len(data["parts"]):
        warn(f"파츠 이름을 대부분 알아보지 못했습니다 ({unknown}/{len(data['parts'])}). 시트의 언어가 Windows OCR에 없거나 (쓴 언어: {', '.join(reading['ocr'])}) "
             "글자가 너무 작을 수 있습니다. 언어는 설정 > 시간 및 언어 > 언어 및 지역 > 언어 추가 에서 설치합니다. 이름과 종류는 parts.json 에서 고칠 수 있습니다.")
    if found.get("title_row"):
        marks["texts"].append((moved(_row_box(found["title_row"])), "title"))
    notes = []
    for note in found.get("sheet_notes", []):
        notes.append({"text": note["text"], "guessed": note["guessed"], "where": note["where"]})
        marks["texts"].append((moved(note["box"]), "sheet"))
    for box in found.get("legend_boxes", []):
        marks["texts"].append((moved(box), "legend"))
    if notes:
        data["notes"] = notes
    if found["illustration_box"]:
        x0, y0, x1, y1 = found["illustration_box"]
        image.crop((x0, y0, x1, y1)).save(folder / "reference.png")
        marks["reference"] = [x0, y0, x1, y1]
        data["reference"] = "reference.png"
    reading["warnings"] = found["warnings"]
    data["reading"] = reading
    save(sheet_folder, data)
    _draw_check(image, data, marks, folder / "parts_check.jpg")
    views = sum(len(p["views"]) for p in data["parts"])
    guessed = sum(v["guessed"] for p in data["parts"] for v in p["views"].values())
    log(f"파츠 {len(data['parts'])}개, 그림 {views}장 (추정 {guessed}장){'' if have_text else ', 글자는 읽지 못함'} -> {folder}")
    if found["warnings"]:
        log(f"확인이 필요한 곳이 {len(found['warnings'])}군데 있습니다 (위의 ! 줄). 그대로 믿지 말고 확인 그림을 보세요.")
    log(f"확인 그림: {folder / 'parts_check.jpg'}")
    return folder


_VIEW_NAME = re.compile(r"^(front|back|side|other)(_[0-9]{1,2})?$")


def _canvas_check(image: Image.Image) -> int:
    """A number that changes when any pixel of the sheet does (CRC32 of its RGB bytes)."""
    return zlib.crc32(image.convert("RGB").tobytes()) & 0xffffffff


def _check_embedded(image: Image.Image, stored: dict) -> dict:
    """What a sheet says about itself, checked before anything on disk is touched. Raises when it cannot be used.

    A breakdown sheet is a picture people pass around, so its text chunk is outside input like the
    picture: it is believed only for the picture it was written for (size and checksum - a sheet edited
    afterwards is read by looking), nothing in it is used as a path (folder and file names are made here,
    from the id, the name and the view), and every mask is decoded and measured first.
    """
    layout, data = stored["layout"], stored["parts"]
    if not isinstance(layout, dict) or not isinstance(data, dict) or not isinstance(data.get("parts"), list):
        raise ValueError("저장된 정보의 구조가 다릅니다")
    if list(layout["canvas"]) != [image.width, image.height]:
        raise ValueError("그림 크기가 저장된 배치와 다릅니다")
    if "check" not in layout:
        raise ValueError("저장된 정보에 그림 확인값이 없습니다 (이전 버전으로 만든 시트)")
    if int(layout["check"]) != _canvas_check(image):
        raise ValueError("시트를 만든 뒤에 그림이 바뀌었습니다")
    background = [float(v) for v in layout["background"]]
    if len(background) != 3:
        raise ValueError("바탕색이 없습니다")
    taken: set[str] = set()
    seen: set[str] = set()
    masks = {}
    for part in data["parts"]:
        number = str(part["id"])
        if not re.fullmatch(r"[0-9A-Za-z]{1,8}", number) or number in seen:
            raise ValueError(f"파츠 번호가 올바르지 않습니다: {number!r}")
        seen.add(number)
        if not isinstance(part.get("views"), dict) or not part["views"]:
            raise ValueError(f"파츠 {number} 에 그림이 없습니다")
        part["id"] = number
        part["name"] = str(part.get("name", number))
        part["folder"] = _slug(number, classify_name(part["name"])["slug"], taken)
        used = part.get("use", True) is not False
        for name, view in part["views"].items():
            if not _VIEW_NAME.match(name) or not isinstance(view, dict):
                raise ValueError(f"파츠 {number} 의 방향 이름이 올바르지 않습니다: {name!r}")
            view["file"] = f"{name}.png"
            if not used:
                continue
            place = layout["views"][number][name]
            x0, y0, x1, y1 = (int(v) for v in place["box"])
            if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                raise ValueError(f"파츠 {number} {name} 의 자리가 그림 밖입니다")
            alpha = Image.open(io.BytesIO(base64.b64decode(place["alpha"])))
            alpha.load()
            if alpha.size != (x1 - x0, y1 - y0):
                raise ValueError(f"파츠 {number} {name} 의 마스크 크기가 자리와 다릅니다")
            masks[(number, name)] = ((x0, y0, x1, y1), np.asarray(alpha.convert("L")).astype(np.float32) / 255.0)
    for key in ("illustration", "illustration_picture"):
        box = layout.get(key)
        if box is not None and not (len(box) == 4 and 0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height):
            raise ValueError("원화의 자리가 그림 밖입니다")
    return {"layout": layout, "data": data, "masks": masks, "background": background}


def _same_picture(a: Image.Image, b: Image.Image) -> bool:
    """Whether two pictures show the same thing at different sizes."""
    if abs(a.width / a.height - b.width / b.height) > 0.02 * (a.width / a.height):
        return False
    small = [np.asarray(i.convert("L").resize((48, 48), Image.BILINEAR)).astype(np.float32) for i in (a, b)]
    return float(np.abs(small[0] - small[1]).mean()) < 10.0


def _read_embedded(image: Image.Image, plan: dict, path: Path, sheet_folder, log) -> Path:
    """One of our own sheets: its content and layout are written in it, nothing is guessed."""
    layout, data, masks = plan["layout"], plan["data"], plan["masks"]
    log(f"분해도 읽기: {path.name} — kk2vrc가 만든 시트라서 저장된 정보를 그대로 씁니다")
    rgb = np.asarray(image.convert("RGB")).astype(np.float32)
    background = np.array(plan["background"], np.float32)
    reference = None
    if layout.get("illustration_picture"):
        reference = image.convert("RGB").crop(tuple(int(v) for v in layout["illustration_picture"]))
    folder, old = _fresh(sheet_folder, log)
    marks = {"panels": {str(k): v for k, v in layout.get("panels", {}).items()}, "headings": layout.get("headings", {}), "texts": [],
             "reference": layout.get("illustration")}
    warnings = []
    kept_parts = []
    for part in data["parts"]:
        target = folder / part["folder"]
        if part.get("use", True) is False:
            # A part switched off is written on the sheet (name, views, notes) but not drawn. Its pictures
            # come along only when this folder had them before.
            before = old / part["folder"] if old else None
            if before and before.is_dir() and all((before / view["file"]).is_file() for view in part["views"].values()):
                shutil.copytree(before, target)
                kept_parts.append(part)
            else:
                warnings.append(f"{part['id']} {part['name']}: 쓰지 않는 파츠(\"use\": false)라 시트에 그림이 없어 가져오지 못했습니다.")
                log("  ! " + warnings[-1])
            continue
        target.mkdir(parents=True, exist_ok=True)
        for name, view in part["views"].items():
            (x0, y0, x1, y1), alpha = masks[(part["id"], name)]
            seen = rgb[y0:y1, x0:x1]
            # The sheet shows part over paper; with the opacity known the part's own colour comes back.
            colour = (seen - (1.0 - alpha[..., None]) * background) / np.maximum(alpha[..., None], 1e-3)
            colour = np.clip(colour, 0, 255)
            solid = alpha > 0.5
            if solid.any():
                nearest = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
                faint = alpha < 0.08
                colour[faint] = colour[nearest[0][faint], nearest[1][faint]]
            rgba = np.dstack([colour, alpha * 255.0]).round().astype(np.uint8)
            Image.fromarray(rgba, "RGBA").save(target / view["file"])
            view["box"] = [x0, y0, x1, y1]
            view["size"] = [x1 - x0, y1 - y0]
            view.pop("objects", None)       # they were measured in the picture file this one replaces
        kept_parts.append(part)
    data["parts"] = kept_parts
    if reference is not None:
        # The illustration on the sheet is a resized copy. When this folder already had the picture itself, keep that.
        before = old / "reference.png" if old else None
        original = None
        if before and before.is_file():
            try:
                with Image.open(before) as opened:
                    opened.load()
                    if _same_picture(opened, reference):
                        original = before
            except Exception:
                original = None
        if original:
            shutil.copy2(original, folder / "reference.png")
        else:
            reference.save(folder / "reference.png")
        data["reference"] = "reference.png"
    else:
        data.pop("reference", None)
    data["source"] = {"kind": "sheet", "file": path.name}
    data["scale_basis"] = "sheet"
    data["reading"] = {"ocr": [], "embedded": True, "warnings": warnings}
    save(sheet_folder, data)
    _draw_check(image, data, marks, folder / "parts_check.jpg")
    log(f"파츠 {len(data['parts'])}개 -> {folder}")
    log(f"확인 그림: {folder / 'parts_check.jpg'}")
    return folder


# ---------------------------------------------------------------------------------------------------------
# compose: parts -> a breakdown sheet

INK = (30, 41, 59)          # headings
TEAL = (15, 118, 110)       # numbers
GREY = (71, 85, 105)        # captions and notes
RED = (200, 30, 45)         # what was guessed
RULE = (51, 65, 85)         # the rules under the title and over the footer
LINE = (203, 213, 225)      # the lines between panels
# How large a part of a kind is shown next to the others when its pictures carry no scale (1 = the largest).
ZOOM_LEAST = 0.55           # the largest part is never drawn smaller than this share of its usual size (430 px on a 1400 px sheet)
_KIND_SIZE = {"top": 0.8, "bodysuit": 0.9, "dress": 1.0, "bottom": 0.75, "skirt": 0.6, "legwear": 0.95, "footwear": 0.6, "gloves": 0.45,
              "neckwear": 0.45, "frill": 0.35, "hair": 1.0, "headwear": 0.42, "eyewear": 0.32, "accessory": 0.36, "prop": 0.55, "other": 0.55}


def _view_order(views: dict) -> list[str]:
    """front, back, side, other, each followed by its further pictures (front_2 ...)."""
    def rank(name):
        base, _, number = name.partition("_")
        return (VIEWS.index(base) if base in VIEWS else len(VIEWS), int(number) if number.isdigit() else 1, name)
    return sorted(views, key=rank)


def _caption_text(name: str, view: dict, language: str, alone: bool) -> tuple[str, str]:
    """(plain part, red part) of the caption under a picture; nothing under a lone, seen front view."""
    words = CAPTIONS[language]
    base, _, number = name.partition("_")
    if alone and base == "front" and not view["guessed"]:
        return "", ""
    text = words.get(base, words["other"]) + (f" {number}" if number else "")
    return text, (words["guess"] if view["guessed"] else "")


def _shown_name(part: dict, language: str) -> str:
    """The name a heading shows: the Korean one on a Korean sheet, the name as written on any other."""
    if language == "ko":
        return part["name_ko"] or part["name"]
    return part["name"] or part["name_ko"]


def _measure(part: dict, images: dict, zoom: float, unit: float, language: str, factor: float, most: float) -> dict:
    """The size a part's panel wants at a zoom, and where its pieces go inside it.

    `most`: the largest zoom these pictures bear (see compose: no cut-out is enlarged beyond 2.5 times). It is
    this part's own limit, so that one thumbnail among the cut-outs stays small in its own panel instead of
    holding every other part down.
    """
    if not part.get("scale"):
        # A part drawn by its kind is never shown smaller than one can make out (parts with a scale keep
        # their proportion whatever comes of it: that is what the scale is for).
        zoom = max(zoom, 120 * unit / (factor * max(max(i.size) for i in images.values())))
    zoom = min(zoom, most)
    caption_font = _font_chain(round(24 * unit))
    note_font = _font_chain(round(23 * unit))
    heading_size = round(33 * unit)
    pad, gap = round(26 * unit), round(40 * unit)
    names = _view_order(part["views"])
    slots, content_height = [], 0
    for name in names:
        image = images[name]
        ratio = factor * zoom
        if abs(ratio - 1.0) < 0.012:        # a picture that is (again) the size it is drawn at is not resampled
            ratio = 1.0
        width, height = max(int(round(image.width * ratio)), 2), max(int(round(image.height * ratio)), 2)
        plain, red = _caption_text(name, part["views"][name], language, len(names) == 1)
        caption_width = _text_width(plain + red, caption_font)
        slots.append({"view": name, "size": (width, height), "caption": (plain, red), "width": max(width, caption_width)})
        content_height = max(content_height, height)
    content_width = sum(s["width"] for s in slots) + gap * (len(slots) - 1)
    name = _shown_name(part, language)
    heading = f"{part['id']}  {name}"
    heading_width = _text_width(heading, _font_chain(heading_size, True))
    floor = round(300 * unit)
    text_width = max(content_width, round(400 * unit))
    notes = []
    for note in part.get("notes", []):
        if note.get("text"):
            for line in _wrap(note["text"], note_font, text_width):
                notes.append((line, bool(note.get("guessed"))))
    longest = max([_text_width(line, note_font) for line, _ in notes], default=0)
    width = max(content_width, min(heading_width, max(content_width, floor)), longest) + 2 * pad
    # A long name takes up to three lines; from the third on the panel grows by them.
    number_width = _text_width(part["id"], _font_chain(heading_size, True)) + round(16 * unit)
    name_lines, name_font = _fit_text(name, heading_size, True, width - 2 * pad - number_width, lines=3)
    name_step = round(name_font[0].size * 1.12)
    heading_extra = max(len(name_lines) - 2, 0) * name_step
    has_caption = any(s["caption"][0] for s in slots)
    line_height = round(34 * unit)
    height = round(20 * unit) + round(46 * unit) + round(14 * unit) + heading_extra + content_height + \
        (round(12 * unit) + line_height if has_caption else 0) + (round(10 * unit) + line_height * len(notes) if notes else 0) + round(22 * unit)
    return {"width": int(width), "height": int(height), "slots": slots, "gap": gap, "pad": pad, "notes": notes, "heading": heading,
            "content": (content_width, content_height), "has_caption": has_caption, "line_height": line_height, "zoom": zoom,
            "name_lines": name_lines, "name_font": name_font, "name_step": name_step, "number_width": number_width, "heading_extra": heading_extra}


def _pack(sizes: list[tuple[int, int]], area_width: int, by_height: bool = False) -> dict | None:
    """Panels into an area of a given width. -> {"height", "boxes": [(x, y, w, h)], "lines": [...], "used": width}

    Like the example sheet: rows of panels at the left, and the tall narrow parts (a wig with braids, long
    socks) as columns over the whole height at the right, with a small panel under a column that leaves
    room. Tall parts in a row would make that row tall and leave it mostly empty. `by_height` fills the
    rows with the tallest panels first instead of in the order of their numbers (the example does not keep
    to the numbers either): with many parts of mixed size that wastes far less room.
    """
    count = len(sizes)
    median = float(np.median([h for _, h in sizes]))
    tall = sorted((i for i in range(count) if sizes[i][1] >= 1.45 * median and sizes[i][1] >= 1.15 * sizes[i][0]),
                  key=lambda i: -sizes[i][1])[:4] if count > 2 else []
    best = None

    def rows_of(members, width):
        rows, row, used = [], [], 0
        if by_height:       # panels of like height share a row; within a row they stay in the order of their numbers
            members = sorted(members, key=lambda i: (-sizes[i][1], i))
        for i in members:
            if row and used + sizes[i][0] > width:
                rows.append(row)
                row, used = [], 0
            row.append(i)
            used += sizes[i][0]
        if row:
            rows.append(row)
        return [sorted(row) for row in rows]

    for k in range(len(tall) + 1):
        columns = [[i] for i in sorted(tall[:k])]
        rest = [i for i in range(count) if not any(i in c for c in columns)]

        def measure():
            widths = [max(sizes[i][0] for i in c) for c in columns]
            rows_width = area_width - sum(widths)
            if rest and rows_width < max(sizes[i][0] for i in rest):
                return None
            rows = rows_of(rest, rows_width)
            rows_height = sum(max(sizes[i][1] for i in row) for row in rows)
            height = max([rows_height] + [sum(sizes[i][1] for i in c) for c in columns])
            return rows, rows_width, widths, height

        state = measure()
        if state is None:
            continue
        # A small panel under a column that leaves room, as long as the whole does not get taller.
        moved = True
        while moved and columns and len(rest) > 1:
            moved = False
            rows, rows_width, widths, height = state
            for column in columns:
                free = height - sum(sizes[i][1] for i in column)
                fits = [i for i in rest if sizes[i][1] <= free and sizes[i][0] <= 1.12 * max(sizes[j][0] for j in column)]
                if not fits:
                    continue
                pick = max(fits, key=lambda i: sizes[i][0] * sizes[i][1])
                column.append(pick)
                rest.remove(pick)
                trial = measure()
                if trial is not None and trial[3] <= height:
                    state, moved = trial, True
                    break
                column.remove(pick)
                rest.append(pick)
                rest.sort()
        rows, rows_width, widths, height = state
        if best is None or height < best[0] - 1:
            best = (height, [list(c) for c in columns], rows, rows_width, widths)
    if best is None:
        return None
    height, columns, rows, rows_width, widths = best
    boxes: list = [None] * count
    lines = []
    row_heights = [max(sizes[i][1] for i in row) for row in rows]
    spare = height - sum(row_heights)
    if rows and spare > 0:
        total = sum(row_heights)
        row_heights = [h + spare * h / total for h in row_heights]
    used = 0
    y = 0.0
    for index, (row, row_height) in enumerate(zip(rows, row_heights)):
        natural = sum(sizes[i][0] for i in row)
        used = max(used, natural)
        stretch = rows_width / natural
        if index == len(rows) - 1 and len(rows) > 1 and stretch > 1.6:
            stretch = 1.6                                  # a short last row is not blown up to the full width
        x = 0.0
        for position, i in enumerate(row):
            w = sizes[i][0] * stretch
            boxes[i] = (int(round(x)), int(round(y)), int(round(w)), int(round(row_height)))
            if position:
                lines.append(("v", int(round(x)), int(round(y)), int(round(y + row_height))))
            x += w
        if index:
            lines.append(("h", int(round(y)), 0, int(round(rows_width))))
        y += row_height
    x = float(rows_width)
    for column, width in zip(columns, widths):
        if rows or column is not columns[0]:
            lines.append(("v", int(round(x)), 0, int(round(height))))
        natural = sum(sizes[i][1] for i in column)
        y = 0.0
        for position, i in enumerate(column):
            h = sizes[i][1] + (height - natural if position == 0 else 0)
            boxes[i] = (int(round(x)), int(round(y)), int(round(width)), int(round(h)))
            if position:
                lines.append(("h", int(round(y)), int(round(x)), int(round(x + width))))
            y += h
        x += width
    return {"height": int(round(height)), "boxes": boxes, "lines": lines, "used": int(used + sum(widths))}


def _border_colour(image: Image.Image) -> tuple | None:
    """The colour around the edge of an illustration when it has one plain backdrop, else None."""
    rgb = np.asarray(image.convert("RGB")).astype(np.int16)
    edge = np.concatenate([rgb[:4].reshape(-1, 3), rgb[-4:].reshape(-1, 3), rgb[:, :4].reshape(-1, 3), rgb[:, -4:].reshape(-1, 3)])
    colour = np.median(edge, axis=0)
    if float((np.abs(edge - colour).max(axis=1) <= 12).mean()) < 0.6:
        return None
    return tuple(int(v) for v in colour)


def compose(sheet_folder, log=print, out=None, width: int | None = None, background=(255, 255, 255), language: str = "ko",
            illustration: bool = True, embed: bool = True) -> Path:
    """parts.json and the cut-outs -> breakdown.png, a sheet in the manner of the user's example.

    Illustration at the left on its own backdrop, a title, one numbered panel per part with its pictures
    side by side, captions under them, notes below; what was guessed in red, and a footer that says so.
    The PNG also carries its content and exact layout as text (CHUNK_KEY), so `read_sheet` takes one of our
    own sheets back without looking; a copy that lost it (JPEG, screenshot) is read like any other sheet.
    """
    if language not in CAPTIONS:
        raise RuntimeError(f"캡션 언어는 {', '.join(CAPTIONS)} 중 하나여야 합니다 (받은 값: {language}).")
    if width is not None and width < 900:
        raise RuntimeError(f"--width 는 900 이상이어야 합니다 (받은 값: {width}). 그보다 좁으면 제목과 캡션을 넣을 자리가 없습니다.")
    data = load(sheet_folder)
    folder = parts_folder(sheet_folder)
    parts = [p for p in data["parts"] if p.get("use", True) and p["views"]]
    if not parts:
        raise RuntimeError(f"{folder / 'parts.json'} 에 쓸 파츠가 없습니다 (\"use\": true 인 파츠가 하나는 있어야 합니다).")
    pictures: dict[str, dict[str, Image.Image]] = {}
    for part in parts:
        pictures[part["id"]] = {}
        for name, view in part["views"].items():
            file = folder / part["folder"] / view["file"]
            if not file.is_file():
                raise RuntimeError(f"파츠 그림이 없습니다: {file}  (parts.json 의 {part['id']} {name})")
            try:
                pictures[part["id"]][name] = Image.open(file).convert("RGBA")
            except Exception as error:
                raise RuntimeError(f"파츠 그림을 열 수 없습니다: {file} ({error}). PNG 그림인지 확인하세요.") from None
    background = tuple(int(v) for v in background)
    count = len(parts)
    canvas_width = int(width or np.clip(1300 + 170 * count, 1600, 3400))
    target_height = canvas_width / 2.3 * max(1.0, (count / 14.0) ** 0.75)     # many parts: a taller sheet, not smaller pictures
    # Print, margins and the usual size of a part go by the width alone. (They used to grow with the height
    # as well: with 24 parts everything but the pictures was half as large again, the panels no longer
    # fitted side by side, and the pictures were shrunk to thumbnails to make up for it.)
    unit = max(canvas_width / 2.3 / 1400.0, 0.62)

    # How large each part is drawn at zoom 1: parts with a scale in proportion, the others by their kind.
    scaled = [p for p in parts if p.get("scale")]
    longest = max((max(i.size) / float(p["scale"]) for p in scaled for i in pictures[p["id"]].values()), default=1.0)
    base = 430 * unit
    factors = {}
    for part in parts:
        if part.get("scale"):
            factors[part["id"]] = base / longest / float(part["scale"])
        else:
            factors[part["id"]] = base * _KIND_SIZE.get(part["kind"], 0.55) / max(max(i.size) for i in pictures[part["id"]].values())
    # No cut-out is enlarged more than 2.5 times. Parts with a scale share one limit (they keep their
    # proportion); every other part has its own, or one 40 px thumbnail would shrink the whole sheet.
    together = min((2.5 / factors[p["id"]] for p in scaled), default=None)
    most = {p["id"]: together if p.get("scale") else 2.5 / factors[p["id"]] for p in parts}
    # The zooms that are tried lie on one fixed ladder (not one that starts at this folder's limit), so
    # that a sheet read back and composed again lands on the same step and comes out the same.
    zoom_top = max(most.values())
    first_step = int(np.ceil(np.log(zoom_top / 8.0) / np.log(0.93))) if zoom_top < 8.0 else 0

    reference = None
    if illustration and (folder / "reference.png").is_file():
        try:
            reference = Image.open(folder / "reference.png")
            reference.load()
        except Exception as error:
            raise RuntimeError(f"원화를 열 수 없습니다: {folder / 'reference.png'} ({error}). 그림 파일이 아니면 지우거나 바꾸세요.") from None
        if reference.mode in ("RGBA", "LA", "P"):
            flat = Image.new("RGB", reference.size, (20, 20, 24))
            flat.paste(reference.convert("RGBA"), (0, 0), reference.convert("RGBA"))
            reference = flat
        reference = reference.convert("RGB")
    margin = round(40 * unit)
    header, footer = round(108 * unit), round(70 * unit)
    mat = round(26 * unit)
    words = SHEET_WORDS[language]
    small_font = _font_chain(round(23 * unit))
    sheet_notes = [n for n in data.get("notes", []) if n.get("text")]
    head_note = " · ".join(n["text"] for n in sheet_notes if n.get("where") == "header")
    foot_note = " · ".join(n["text"] for n in sheet_notes if n.get("where") != "header")
    if not foot_note and len(scaled) > 1:
        foot_note = words["sizes"]

    def band_for(height):
        if reference is None:
            return 0
        # as wide as the picture will be drawn (whole pixels), so that the illustration taken from one of our
        # own sheets asks for the very band it had there
        wide = max(int(reference.width * (height - 2 * mat) / reference.height + 1e-6), 1)
        if 0 <= height - 2 * mat - reference.height <= 3:      # it is that picture already (drawn whole pixels high)
            wide = reference.width
        return int(min(wide + 2 * mat, 0.32 * canvas_width))

    band = band_for(target_height)
    plan = None
    for _ in range(3):
        area_width = canvas_width - band - 2 * margin
        area_most = target_height - header - footer
        # The largest zoom whose panels fit the height. When none does down to ZOOM_LEAST (many parts with
        # several views and notes: below some zoom the panels are all headings and text and stop
        # shrinking), the sheet becomes taller instead - not the pictures smaller and smaller on a sheet
        # that is tall anyway.
        tried = []
        chosen = None
        for step in range(first_step, first_step + 75):
            zoom = 8.0 * 0.93 ** step
            measured = [_measure(p, pictures[p["id"]], zoom, unit, language, factors[p["id"]], most[p["id"]]) for p in parts]
            sizes = [(m["width"], m["height"]) for m in measured]
            tries = [t for t in (_pack(sizes, area_width), _pack(sizes, area_width, by_height=True)) if t is not None]
            if not tries:
                continue
            fitting = [t for t in tries if t["height"] <= area_most]
            # in the order of the numbers when that fits, else whichever is shorter
            packed = fitting[0] if fitting else min(tries, key=lambda t: t["height"])
            tried.append((zoom, measured, packed))
            if fitting:
                chosen = tried[-1]
                break
            if zoom < ZOOM_LEAST:
                break
        if chosen is None and tried:
            chosen = tried[-1]
        if chosen is None:
            raise RuntimeError("파츠를 시트에 배치하지 못했습니다. 파츠 이름이나 메모가 너무 길지 않은지 확인하세요.")
        zoom, measured, packed = chosen
        plan = (zoom, measured, packed, area_width, band)
        narrow = packed["used"] < 0.82 * area_width and canvas_width > 1100 * unit + band
        height = header + packed["height"] + footer
        if narrow:                                         # few parts: a sheet as wide as its content
            canvas_width = int(max(packed["used"] + 2 * margin + band, 1100 * unit + band))
            continue
        new_band = band_for(max(height, 16 * round(54 * unit)))
        if abs(new_band - band) <= 4:
            break
        band = new_band
    zoom, measured, packed, area_width, band = plan
    canvas_height = int(max(header + packed["height"] + footer, 16 * round(54 * unit)))
    spare = canvas_height - (header + packed["height"] + footer)

    canvas = Image.new("RGB", (canvas_width, canvas_height), background)
    draw = ImageDraw.Draw(canvas)
    layout = {"canvas": [canvas_width, canvas_height], "background": list(background), "illustration": None, "illustration_picture": None,
              "panels": {}, "headings": {}, "views": {}}
    if reference is not None:
        backdrop = _border_colour(reference)
        if backdrop is None or max(abs(backdrop[c] - background[c]) for c in range(3)) < 60:
            backdrop = (34, 36, 42)       # a light picture gets a dark mat: the block must stand apart from the paper
        draw.rectangle([0, 0, band - 1, canvas_height], fill=backdrop)
        room = (band - 2 * mat, canvas_height - 2 * mat)
        ratio = min(room[0] / reference.width, room[1] / reference.height)
        size = (max(int(reference.width * ratio + 1e-6), 1), max(int(reference.height * ratio + 1e-6), 1))
        if abs(size[0] - reference.width) <= 2 and abs(size[1] - reference.height) <= 2:
            size = reference.size       # an illustration taken from one of our sheets goes back as it is, not resampled once more
        at = ((band - size[0]) // 2, (canvas_height - size[1]) // 2)
        canvas.paste(reference if size == reference.size else reference.resize(size, Image.LANCZOS), at)
        layout["illustration"] = [0, 0, band, canvas_height]
        layout["illustration_picture"] = [at[0], at[1], at[0] + size[0], at[1] + size[1]]

    left = band + margin
    right = canvas_width - margin
    # Title.
    title = (data.get("title") or Path(sheet_folder).name).strip()
    has_word = any(_plain(w["sheet"]).replace(" ", "") in _plain(title).replace(" ", "") for w in SHEET_WORDS.values())
    word_font = _font_chain(round(40 * unit), True)
    word_width = 0 if has_word else _text_width(words["sheet"], word_font) + round(56 * unit)
    head_width = 0
    if head_note:       # what the sheet says beside its title (a series name) stands at the right, small
        head_lines, head_font = _fit_text(head_note, round(26 * unit), False, int(0.3 * (right - left)), lines=1)
        head_width = _text_width(head_lines[0], head_font) + round(40 * unit)
    lines, title_font = _fit_text(title, round(54 * unit), True, right - left - word_width - head_width, smallest=0.6, lines=1)
    baseline = round(74 * unit)
    drawn = _draw_text(draw, left, baseline, lines[0], title_font, INK)
    if head_note:
        _draw_text(draw, right - head_width + round(40 * unit), baseline - round(2 * unit), head_lines[0], head_font, GREY)
    if not has_word:
        x = left + drawn + round(28 * unit)
        draw.line([x, baseline - round(38 * unit), x, baseline + round(4 * unit)], fill=LINE, width=max(2, round(2 * unit)))
        _draw_text(draw, x + round(28 * unit), baseline - round(2 * unit), words["sheet"], word_font, TEAL)
    rule = max(2, round(3 * unit))
    draw.rectangle([left, header - round(14 * unit), right, header - round(14 * unit) + rule - 1], fill=RULE)
    top = header
    bottom = top + packed["height"] + spare
    draw.rectangle([left, bottom + round(8 * unit), right, bottom + round(8 * unit) + rule - 1], fill=RULE)
    footer_base = bottom + round(48 * unit)
    red_width = _text_width(words["footer"], small_font)
    _draw_text(draw, right - red_width, footer_base, words["footer"], small_font, RED)
    if foot_note:
        foot_lines, foot_font = _fit_text(foot_note, round(23 * unit), False, right - left - red_width - round(60 * unit), smallest=0.8, lines=1)
        _draw_text(draw, left, footer_base, foot_lines[0], foot_font, GREY)

    # Lines between panels; they stop short of each other, as drawn rules do.
    thin = max(2, round(2 * unit))
    inset = round(12 * unit)
    for kind, at, start, end in packed["lines"]:
        if kind == "h":
            draw.rectangle([left + start + (inset if start else 0), top + at, left + end - inset, top + at + thin - 1], fill=LINE)
        else:
            draw.rectangle([left + at, top + start + inset, left + at + thin - 1, top + end - inset + (spare if end >= packed["height"] else 0)], fill=LINE)

    caption_font = _font_chain(round(24 * unit))
    note_font = _font_chain(round(23 * unit))
    for part, plan_of_part, box in zip(parts, measured, packed["boxes"]):
        x0, y0, w, h = box
        x0, y0 = left + x0, top + y0
        layout["panels"][part["id"]] = [x0, y0, x0 + w, y0 + h]
        pad = plan_of_part["pad"]
        # Heading: number in teal, name in ink; made to fit the panel.
        number = part["id"]
        number_font = _font_chain(round(33 * unit), True)
        number_width, name_lines, name_font = plan_of_part["number_width"], plan_of_part["name_lines"], plan_of_part["name_font"]
        if len(name_lines) > 1:     # the panel may have come out wider than it asked for: the name may fit on fewer lines now
            again, again_font = _fit_text(_shown_name(part, language), round(33 * unit), True, w - 2 * pad - number_width, lines=3)
            if len(again) < len(name_lines):
                name_lines, name_font = again, again_font
        name_width = max(_text_width(line, name_font) for line in name_lines)
        hx = x0 + (w - number_width - name_width) / 2
        base_y = y0 + round(20 * unit) + round(36 * unit)
        if len(name_lines) > 1:
            base_y -= round(12 * unit)
        _draw_text(draw, hx, base_y, number, number_font, TEAL)
        for index, line in enumerate(name_lines):
            _draw_text(draw, hx + number_width, base_y + index * plan_of_part["name_step"], line, name_font, INK)
        layout["headings"][part["id"]] = [int(hx), int(base_y - round(32 * unit)), int(hx + number_width + name_width),
                                          int(base_y + round(8 * unit) + (len(name_lines) - 1) * plan_of_part["name_step"])]
        # Pictures, as a group in the middle of what room the panel has.
        content_width, content_height = plan_of_part["content"]
        text_rows = (round(12 * unit) + plan_of_part["line_height"] if plan_of_part["has_caption"] else 0) + \
            (round(10 * unit) + plan_of_part["line_height"] * len(plan_of_part["notes"]) if plan_of_part["notes"] else 0)
        area_top = y0 + round(20 * unit) + round(46 * unit) + round(14 * unit) + plan_of_part["heading_extra"]
        area_bottom = y0 + h - round(22 * unit) - text_rows
        cy = (area_top + area_bottom) / 2
        x = x0 + (w - content_width) / 2
        layout["views"][part["id"]] = {}
        lowest = 0
        for slot in plan_of_part["slots"]:
            image = pictures[part["id"]][slot["view"]]
            # premultiplied while scaling: transparent pixels must not lend their colour to the edge
            resized = image.convert("RGBa").resize(slot["size"], Image.LANCZOS).convert("RGBA")
            px = int(round(x + (slot["width"] - slot["size"][0]) / 2))
            py = int(round(cy - content_height / 2 + (content_height - slot["size"][1])))      # stand on one line
            canvas.paste(resized, (px, py), resized)
            lowest = max(lowest, py + slot["size"][1])
            stored = io.BytesIO()
            resized.getchannel("A").save(stored, format="PNG", optimize=True)
            layout["views"][part["id"]][slot["view"]] = {"box": [px, py, px + slot["size"][0], py + slot["size"][1]],
                                                         "alpha": base64.b64encode(stored.getvalue()).decode("ascii")}
            slot["centre"] = x + slot["width"] / 2
            x += slot["width"] + plan_of_part["gap"]
        line_y = lowest + round(12 * unit)
        if plan_of_part["has_caption"]:
            for slot in plan_of_part["slots"]:
                plain, red = slot["caption"]
                if not plain:
                    continue
                total = _text_width(plain + red, caption_font)
                cx = slot["centre"] - total / 2
                moved = _draw_text(draw, cx, line_y + round(25 * unit), plain, caption_font, GREY)
                if red:
                    _draw_text(draw, cx + moved, line_y + round(25 * unit), red, caption_font, RED)
            line_y += plan_of_part["line_height"] + round(10 * unit)
        else:
            line_y += round(6 * unit)
        for line, guessed in plan_of_part["notes"]:
            total = _text_width(line, note_font)
            _draw_text(draw, x0 + (w - total) / 2, line_y + round(25 * unit), line, note_font, RED if guessed else GREY)
            line_y += plan_of_part["line_height"]

    target = Path(out) if out else Path(sheet_folder) / "breakdown.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    info = None
    if embed:
        from PIL import PngImagePlugin

        # What `read_sheet` will hand back: the same parts, their pictures now as large as drawn here.
        # Parts that are switched off come along as content only (name, views, notes; no picture), so that
        # reading the sheet back into its own folder does not silently drop them.
        carried = json.loads(json.dumps({k: v for k, v in data.items() if k != "reading"}))
        carried["parts"] = [p for p in carried["parts"] if p["views"]]
        drawn_zoom = {p["id"]: m["zoom"] for p, m in zip(parts, measured)}
        for part in carried["parts"]:
            if part.get("scale") and part["id"] in drawn_zoom:
                ratio = factors[part["id"]] * drawn_zoom[part["id"]]
                part["scale"] = round(float(part["scale"]) * (1.0 if abs(ratio - 1.0) < 0.012 else ratio), 6)
        layout["check"] = _canvas_check(canvas)
        info = PngImagePlugin.PngInfo()
        info.add_itxt(CHUNK_KEY, json.dumps({"layout": layout, "parts": carried}, ensure_ascii=False), zip=True)
    canvas.save(target, pnginfo=info)
    log(f"분해도: {target} ({canvas_width}×{canvas_height}, 파츠 {count}개, 배율 {zoom:.2f})")
    return target


# ---------------------------------------------------------------------------------------------------------
# Comparing two readings (for the tests)


def drawn_places(sheet, tight: bool = True) -> dict | None:
    """{part id: {view: [x0, y0, x1, y1]}}: where a sheet made by `compose` says its pictures are (the box of
    what is not transparent). None for a sheet without the text chunk. For the tests: the known truth of
    WHERE a picture is, which names and flags alone do not show."""
    text = _png_text(Path(sheet), CHUNK_KEY) if Path(sheet).suffix.lower() == ".png" else None
    if not text:
        return None
    places: dict = {}
    for number, views in json.loads(text)["layout"]["views"].items():
        for name, place in views.items():
            x0, y0 = place["box"][:2]
            if not tight:       # the whole picture with its transparent margin: what the embedded way hands back
                places.setdefault(number, {})[name] = [int(v) for v in place["box"]]
                continue
            alpha = np.asarray(Image.open(io.BytesIO(base64.b64decode(place["alpha"]))).convert("L")) > 40
            ys, xs = np.nonzero(alpha)
            if len(xs):
                places.setdefault(number, {})[name] = [int(x0 + xs.min()), int(y0 + ys.min()), int(x0 + xs.max() + 1), int(y0 + ys.max() + 1)]
    return places


def _overlap(a, b) -> float:
    """Intersection over union of two boxes."""
    shared = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / total if total > 0 else 0.0


def compare(truth: dict, read: dict, places: dict | None = None) -> dict:
    """How much of a known parts.json a reading got right. Parts are matched by id.

    -> {"parts": (right, of), "views": ..., "guessed": ..., "counts": ..., "notes": ..., "misses": [text]}
    views: the part has exactly the truth's view names; guessed and counts: per view of the truth;
    notes: per part, whether "some note is marked guessed" agrees.
    places ({id: {view: box}} in the coordinates of the picture that was read) adds "places": per view of
    the truth, whether the picture saved under that name is the one that stands there (overlap of 0.6 or
    more). Without it a reading that swaps two pictures, or cuts a frame out with one, scores full marks.
    """
    score = {key: [0, 0] for key in ("parts", "views", "guessed", "counts", "notes")}
    misses = []
    found = {p["id"]: p for p in read.get("parts", [])}
    for part in truth["parts"]:
        if not part.get("use", True):
            continue
        score["parts"][1] += 1
        score["views"][1] += 1
        score["notes"][1] += 1
        score["guessed"][1] += len(part["views"])
        score["counts"][1] += len(part["views"])
        other = found.get(part["id"])
        if other is None:
            misses.append(f"{part['id']}: 파츠 없음")
            if places and part["id"] in places:
                score.setdefault("places", [0, 0])[1] += len([n for n in places[part["id"]] if n in part["views"]])
            continue
        score["parts"][0] += 1
        if set(other["views"]) == set(part["views"]):
            score["views"][0] += 1
        else:
            misses.append(f"{part['id']}: 방향 {sorted(other['views'])} (정답 {sorted(part['views'])})")
        for name, view in part["views"].items():
            seen = other["views"].get(name)
            if seen is None:
                continue
            if bool(seen["guessed"]) == bool(view["guessed"]):
                score["guessed"][0] += 1
            else:
                misses.append(f"{part['id']} {name}: 추정={seen['guessed']} (정답 {view['guessed']})")
            if int(seen["count"]) == int(view.get("count", 1)):
                score["counts"][0] += 1
            else:
                misses.append(f"{part['id']} {name}: 개수={seen['count']} (정답 {view.get('count', 1)})")
        for name, box in (places or {}).get(part["id"], {}).items():
            if name not in part["views"]:
                continue
            score.setdefault("places", [0, 0])[1] += 1
            seen = other["views"].get(name)
            fit = _overlap(seen["box"], box) if seen and seen.get("box") else 0.0
            # (a pair of glasses 12 px high: a few pixels of margin are half its box)
            slack = [max(6.0, 0.04 * (box[2] - box[0])), max(6.0, 0.04 * (box[3] - box[1]))] * 2
            close = bool(seen and seen.get("box")) and all(abs(seen["box"][k] - box[k]) <= slack[k] for k in range(4))
            if fit >= 0.6 or close:
                score["places"][0] += 1
            else:
                misses.append(f"{part['id']} {name}: 다른 자리의 그림 (겹침 {fit:.2f})")
        want = any(n.get("guessed") for n in part.get("notes", []))
        have = any(n.get("guessed") for n in other.get("notes", []))
        if want == have:
            score["notes"][0] += 1
        else:
            misses.append(f"{part['id']}: 추정 메모 {'있음' if have else '없음'} (정답 {'있음' if want else '없음'})")
    extra = [p["id"] for p in read.get("parts", []) if p["id"] not in {q["id"] for q in truth["parts"]}]
    if extra:
        misses.append(f"정답에 없는 파츠: {', '.join(extra)}")
    result = {key: tuple(value) for key, value in score.items()}
    result["misses"] = misses
    result["extra"] = len(extra)
    return result
