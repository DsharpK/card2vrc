"""The window in which the list of parts (parts_plan.json, see parts_gen.py) is corrected before anything is drawn.

    python -m kk2vrc.gui_parts <sheet folder>

The illustration stands on the left (wheel: zoom, drag: move), the parts on the right, one block each: what the
image model is told about the part (`words`) is the wide box, since that is what decides the result.

`Plan` is the file alone: it reads, changes, checks and writes parts_plan.json and knows nothing of the window
(scripts\\dev_gui_parts_test.py drives it without one). What it does not know of the file it leaves as it found
it: every other key, the order of the keys, the line ends. `Editor` is the window around a Plan.
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

PLAN_FILE = "parts_plan.json"
BACKUP_FILE = PLAN_FILE + ".bak"

# parts.KINDS and the keys parts_gen.read_plan accepts, repeated here so that the window opens without loading
# the image libraries behind them (dev_gui_parts_test.py checks that they still agree).
KINDS = ("top", "bodysuit", "dress", "bottom", "skirt", "legwear", "footwear", "gloves", "neckwear", "frill",
         "hair", "headwear", "eyewear", "accessory", "prop", "other")
KIND_KO = {"top": "상의", "bodysuit": "바디슈트", "dress": "원피스", "bottom": "하의", "skirt": "치마", "legwear": "양말·스타킹",
           "footwear": "신발", "gloves": "장갑·팔 소매", "neckwear": "목 장식", "frill": "프릴", "hair": "머리카락", "headwear": "모자류",
           "eyewear": "안경", "accessory": "장신구", "prop": "소품", "other": "기타"}
KEYS = ("auto", "green", "magenta", "blue", "grey")
KEY_KO = {"auto": "자동", "green": "초록", "magenta": "자홍", "blue": "파랑", "grey": "회색"}

SIDES = ("both", "left", "right")
SIDE_KO = {"both": "양쪽", "left": "왼쪽만", "right": "오른쪽만"}
ARM = ("wrist", "forearm", "elbow", "upper arm")
LEG = ("ankle", "calf", "knee", "thigh")
# The lengths a kind can be told (no entry = none), as parts_gen.part_keys takes them: gloves an arm's, socks and
# shoes a leg's, anything else either - offered where it has a meaning (sleeves; a band or frill on an arm or a leg).
LENGTHS = {"gloves": ARM, "legwear": LEG, "footwear": LEG, "top": ARM, "dress": ARM, "bodysuit": ARM,
           "accessory": ARM + LEG, "frill": ARM + LEG, "other": ARM + LEG}
LENGTH_KO = {"wrist": "손목까지", "forearm": "아래팔까지", "elbow": "팔꿈치까지", "upper arm": "위팔까지",
             "ankle": "발목까지", "calf": "종아리까지", "knee": "무릎까지", "thigh": "허벅지까지"}
SAME = "그대로"
COLOUR_AUTO = "원화에서 자동"
COLOUR_CHOOSE = "색 고르기…"
# The keys a part may leave out, with what leaving them out means.
DEFAULTS = {"side": "both", "length": None, "colour": "keep"}
_ORDER = ("id", "kind", "words", "short", "name_ko", "side", "length", "colour")     # where a new optional key goes
_HEX = re.compile(r"#[0-9a-fA-F]{6}\Z")

WORDS_HINT = "영어 설명(words)은 모델에 그대로 전달됩니다. 색, 길이, 소재, 장식을 영어로 구체적으로: white cuffs, wrist-length, sheer grey"
SIDE_HINT = "왼쪽·오른쪽은 입은 사람 기준 (마주 보는 그림에서는 반대쪽)"


class PlanError(RuntimeError):
    """parts_plan.json cannot be read or may not be written as it is; the message is for the user."""


def _put(part: dict, key: str, value) -> None:
    """part[key] = value; a new optional key goes behind the keys it belongs with instead of to the very end."""
    if key in part or key not in DEFAULTS:
        part[key] = value
        return
    before = _ORDER[:_ORDER.index(key)]
    items = list(part.items())
    at = max((index for index, (name, _) in enumerate(items) if name in before), default=len(items) - 1) + 1
    items.insert(at, (key, value))
    part.clear()
    part.update(items)


class Plan:
    """parts_plan.json of one sheet folder."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.path = self.folder / PLAN_FILE
        if not self.path.is_file():
            raise PlanError(f"{self.path} 가 없습니다. 먼저 '① 파츠 목록 만들기'를 하세요.")
        raw = self.path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
            self.data = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise PlanError(f"{self.path} 를 읽을 수 없습니다 ({error}). 손으로 고쳤다면 쉼표와 따옴표를 확인하세요.") from None
        if not isinstance(self.data, dict) or not isinstance(self.data.get("parts"), list) \
                or any(not isinstance(part, dict) for part in self.data["parts"]):
            raise PlanError(f"{self.path} 에 \"parts\" 목록이 없습니다.")
        # Written back the way it was found: parts_gen writes CRLF on Windows and no line end at the end.
        self.newline = "\r\n" if b"\r\n" in raw else "\n"
        self.tail = text[len(text.rstrip("\r\n")):].replace("\r\n", "\n")
        self.disk = raw                                     # the file as this window last saw it
        self.had = [set(part) for part in self.parts]       # the keys each part came with
        self.used = {int(number) for number in self._numbers()}     # every number seen, so that none is given twice
        for made in (self.folder / "parts").glob("[0-9][0-9]_*"):   # pictures drawn for a number stay behind it
            self.used.add(int(made.name[:2]))
        self.backed_up = False
        self.saved = self.text()
        self._drawn = self._drawing()

    @property
    def parts(self) -> list:
        return self.data["parts"]

    def _numbers(self):
        return [part["id"] for part in self.parts if isinstance(part.get("id"), str) and part["id"].isascii() and part["id"].isdigit()]

    def text(self) -> str:
        """The file's content for what is in memory now."""
        return (json.dumps(self.data, ensure_ascii=False, indent=1) + self.tail).replace("\n", self.newline)

    def dirty(self) -> bool:
        return self.text() != self.saved

    def changed_outside(self) -> bool:
        try:
            return self.path.read_bytes() != self.disk
        except OSError:
            return True

    # -- reading and changing ---------------------------------------------------------------------------

    def get(self, index: int, key: str):
        part = self.parts[index]
        if key in DEFAULTS:
            return part.get(key, DEFAULTS[key])
        if key in ("use", "build"):
            return bool(part.get(key, True))
        return part.get(key)

    def set(self, index: int, key: str, value) -> None:
        part = self.parts[index]
        if key in DEFAULTS and value == DEFAULTS[key] and key not in self.had[index]:
            part.pop(key, None)         # as good as not said: the file stays as it was
        elif key not in part or part[key] != value or type(part[key]) is not type(value):
            _put(part, key, value)
        if key == "kind" and part.get("length") is not None and part["length"] not in LENGTHS.get(value, ()):
            self.set(index, "length", None)     # "to the wrist" means nothing on a sock

    def set_top(self, key: str, value) -> None:
        if key not in self.data and value == {"title": "", "key": "auto"}.get(key):
            return
        if self.data.get(key) != value or key not in self.data:
            self.data[key] = value

    def next_id(self) -> str:
        self.used.update(int(number) for number in self._numbers())
        number = max(self.used, default=0) + 1
        if number > 99:     # two digits only: then a number nothing in the list has
            number = next((free for free in range(1, 100) if f"{free:02d}" not in self._numbers()), 99)
        self.used.add(number)
        return f"{number:02d}"

    def add(self) -> int:
        """A new empty part at the end. layer and slug are left to parts_gen.read_plan, which derives them from kind and words."""
        self.parts.append({"id": self.next_id(), "kind": "accessory", "words": "", "short": "", "name_ko": "", "build": True, "use": True,
                           "check": False, "notes": [], "tags": []})
        self.had.append(set(self.parts[-1]))
        return len(self.parts) - 1

    def duplicate(self, index: int) -> int:
        """A copy right below with the next free number. A part worn on both sides becomes a right/left pair
        (the usual reason to copy: one sock differs from the other)."""
        new = copy.deepcopy(self.parts[index])
        new["id"] = self.next_id()
        side = self.get(index, "side")
        if side == "both":
            self.set(index, "side", "right")
            side = "right"
        if side in ("left", "right"):
            _put(new, "side", "left" if side == "right" else "right")
        self.parts.insert(index + 1, new)
        self.had.insert(index + 1, set(new))
        return index + 1

    def move(self, index: int, step: int) -> int:
        other = index + step
        if not 0 <= other < len(self.parts):
            return index
        for rows in (self.parts, self.had):
            rows[index], rows[other] = rows[other], rows[index]
        return other

    def delete(self, index: int) -> None:
        del self.parts[index]
        del self.had[index]

    # -- checking and writing ---------------------------------------------------------------------------

    def label(self, index: int) -> str:
        part = self.parts[index]
        about = ", ".join(str(word) for word in (part.get("id"), part.get("name_ko")) if word)
        return f"{index + 1}번째 파츠" + (f" (번호 {about})" if about else "")

    def validate(self) -> list[tuple[int, str, str]]:
        """What would stop parts_gen.read_plan or spoil the drawing: (row, field, sentence) each."""
        errors, taken = [], {}
        for index, part in enumerate(self.parts):
            row, number = self.label(index), part.get("id")
            if not (isinstance(number, str) and len(number) == 2 and number.isascii() and number.isdigit()):
                errors.append((index, "id", f"{row}: 번호가 두 자리 숫자가 아닙니다 (지금: {number!r})."))
            elif number in taken:
                errors.append((index, "id", f"{row}: 번호 {number} 가 {taken[number] + 1}번째 파츠와 겹칩니다."))
            else:
                taken[number] = index
            if part.get("kind") not in KINDS:
                errors.append((index, "kind", f"{row}: 종류를 골라 주세요 (지금: {part.get('kind')!r})."))
            if not str(part.get("words") or "").strip():
                errors.append((index, "words", f"{row}: 영어 설명(words)이 비어 있습니다."
                               + ("" if part.get("build", True) and part.get("use", True) else " 만들지 않는 파츠도 한두 단어는 적어야 목록을 읽을 수 있습니다.")))
            if not str(part.get("short") or "").strip():
                errors.append((index, "short", f"{row}: 짧은 이름(short)이 비어 있습니다 (예: jacket)."))
        if not self.parts:
            errors.append((-1, "", "파츠가 하나도 없습니다. '파츠 추가'로 넣어 주세요."))
        return errors

    def renumber(self) -> list[int]:
        """Gives every part whose number is missing, malformed or taken a free one. Returns the rows changed."""
        changed = []
        for index, field, _ in self.validate():
            if field == "id":
                self.parts[index]["id"] = ""        # out of the way before the next free number is looked for
                changed.append(index)
        for index in changed:
            self.set(index, "id", self.next_id())
        return changed

    def _drawing(self) -> dict:
        """What the image model is told of each part. Side, length and colour are not in it: parts_gen applies those
        to the finished pictures by rule (fit_parts), nothing is drawn again for them."""
        said = {str(part.get("id")): (part.get("kind"), part.get("words")) for part in self.parts}
        said[""] = self.data.get("key", "auto")
        return said

    def redo(self) -> list[str]:
        """The --redo words for what changed since the last save: the numbers of the parts described differently,
        or "turnaround" when the mannequin colour changed (everything is drawn on it)."""
        now = self._drawing()
        if now[""] != self._drawn[""]:
            return ["turnaround"]
        return sorted(number for number, said in now.items() if number and number in self._drawn and said != self._drawn[number])

    def save(self) -> list[str]:
        """Writes the file (the file as it was when this window opened stays as parts_plan.json.bak). Returns redo()."""
        errors = self.validate()
        if errors:
            raise PlanError("\n".join(message for _, _, message in errors))
        text = self.text()
        if not self.backed_up and self.path.is_file():
            shutil.copyfile(self.path, self.folder / BACKUP_FILE)
        self.backed_up = True
        raw = text.encode("utf-8")
        partial = self.path.with_name(PLAN_FILE + ".writing")
        partial.write_bytes(raw)
        os.replace(partial, self.path)
        again = self.redo()
        self.disk, self.saved, self._drawn = raw, text, self._drawing()
        return again


# ---------------------------------------------------------------------------------------------------------
# The window. tkinter is loaded from here on only.

import tkinter as tk  # noqa: E402
from tkinter import colorchooser, filedialog, messagebox, ttk  # noqa: E402
from tkinter import font as tkfont  # noqa: E402


class PictureView:
    """A picture on a canvas: fitted at first, the wheel zooms about the pointer, dragging moves it."""

    BACKS = ((30, 32, 40), (236, 238, 242), (120, 126, 136))     # behind a see-through picture; the button goes round them

    def __init__(self, parent, on_click=None):
        self.canvas = tk.Canvas(parent, highlightthickness=0, width=300, height=300, cursor="hand2")
        self.on_click = on_click        # (x, y) on the canvas -> True when the click was taken (the eyedropper)
        self.image = self.flat = self._photo = self._grip = None
        self.scale, self.left, self.top, self.fitted, self.back = 1.0, 0.0, 0.0, True, 0
        self.note = ""
        self.canvas.bind("<Configure>", lambda event: self.fit() if self.fitted else self.draw())
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<Double-Button-1>", lambda event: self.fit())
        self._paint()

    def open(self, path) -> bool:
        from PIL import Image
        try:
            picture = Image.open(path)
            picture.load()
            self.image = picture.convert("RGBA")
        except (OSError, ValueError, SyntaxError):
            self.image = self.flat = None
            self.draw()
            return False
        self._paint()
        self.fit()
        return True

    def _paint(self) -> None:
        from PIL import Image
        back = self.BACKS[self.back]
        self.canvas.configure(background="#%02x%02x%02x" % back)
        if self.image is not None:
            self.flat = Image.alpha_composite(Image.new("RGBA", self.image.size, back + (255,)), self.image).convert("RGB")

    def next_back(self) -> None:
        self.back = (self.back + 1) % len(self.BACKS)
        self._paint()
        self.draw()

    def _room(self) -> tuple[int, int]:
        return max(self.canvas.winfo_width(), 2), max(self.canvas.winfo_height(), 2)

    def _fit_scale(self) -> float:
        wide, high = self._room()
        return min(wide / self.image.width, high / self.image.height)

    def fit(self) -> None:
        self.fitted = True
        if self.image is not None:
            self.scale = self._fit_scale()
            self._settle()
        self.draw()

    def _settle(self) -> None:
        """Keeps the picture in the pane: centred along a side it does not fill, never dragged off the other."""
        wide, high = self._room()
        for name, room, size in (("left", wide, self.image.width), ("top", high, self.image.height)):
            seen = room / self.scale
            setattr(self, name, (size - seen) / 2 if seen >= size else min(max(getattr(self, name), 0.0), size - seen))

    def zoom(self, factor: float, x: float, y: float) -> None:
        if self.image is None:
            return
        least = self._fit_scale()
        scale = min(max(self.scale * factor, least), 16.0)
        self.left += x / self.scale - x / scale      # the point under the pointer stays under it
        self.top += y / self.scale - y / scale
        self.scale, self.fitted = scale, scale <= least * 1.0001
        self._settle()
        self.draw()

    def wheel(self, event) -> None:
        self.zoom(1.25 if event.delta > 0 else 0.8, event.x_root - self.canvas.winfo_rootx(), event.y_root - self.canvas.winfo_rooty())

    def _press(self, event) -> None:
        if self.on_click and self.on_click(event.x, event.y):
            self._grip = None
            return
        self._grip = (event.x, event.y, self.left, self.top)

    def _drag(self, event) -> None:
        if self._grip is None or self.image is None:
            return
        x, y, left, top = self._grip
        self.left, self.top = left - (event.x - x) / self.scale, top - (event.y - y) / self.scale
        self._settle()
        self.draw(quick=True)

    def _release(self, event) -> None:
        if self._grip is not None:
            self._grip = None
            self.draw()

    def point(self, x: float, y: float):
        """Canvas point -> pixel of the picture, None outside it."""
        if self.image is None:
            return None
        across, down = self.left + x / self.scale, self.top + y / self.scale
        return (int(across), int(down)) if 0 <= across < self.image.width and 0 <= down < self.image.height else None

    def colour_at(self, x: float, y: float):
        """"#rrggbb" of the picture under a canvas point (the mean of the 3x3 pixels there that are not see-through), or None."""
        at = self.point(x, y)
        if at is None:
            return None
        patch = self.image.crop((max(at[0] - 1, 0), max(at[1] - 1, 0), min(at[0] + 2, self.image.width), min(at[1] + 2, self.image.height)))
        solid = [pixel[:3] for pixel in patch.getdata() if pixel[3] >= 128]
        if not solid:
            return None
        return "#%02x%02x%02x" % tuple(round(sum(pixel[channel] for pixel in solid) / len(solid)) for channel in range(3))

    def draw(self, quick: bool = False) -> None:
        from PIL import Image, ImageTk
        canvas = self.canvas
        canvas.delete("all")
        wide, high = self._room()
        if self.image is None:
            light = self.back != 1
            canvas.create_text(wide // 2, high // 2, text=self.note, width=max(wide - 24, 60), justify="center", fill="#d8dce4" if light else "#30343c")
            return
        scale = self.scale
        box = (max(int(self.left), 0), max(int(self.top), 0),
               min(int(self.left + wide / scale) + 1, self.image.width), min(int(self.top + high / scale) + 1, self.image.height))
        if box[2] <= box[0] or box[3] <= box[1]:
            return
        size = (max(round((box[2] - box[0]) * scale), 1), max(round((box[3] - box[1]) * scale), 1))
        how = Image.NEAREST if scale >= 3 else Image.BILINEAR if quick or scale >= 1 else Image.LANCZOS
        self._photo = ImageTk.PhotoImage(self.flat.crop(box).resize(size, how), master=canvas)
        canvas.create_image(round((box[0] - self.left) * scale), round((box[1] - self.top) * scale), anchor="nw", image=self._photo)


class Hint:
    """A line of explanation that appears while the pointer rests on a widget."""

    def __init__(self, widget, text: str):
        self.widget, self.text, self.tip, self.wait = widget, text, None, None
        widget.bind("<Enter>", self._enter, add="+")
        widget.bind("<Leave>", self._leave, add="+")
        widget.bind("<ButtonPress>", self._leave, add="+")

    def _enter(self, _event) -> None:
        self._leave(None)
        self.wait = self.widget.after(450, self._show)

    def _show(self) -> None:
        self.wait = None
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        tk.Label(self.tip, text=self.text, justify="left", background="#fffbe6", relief="solid", borderwidth=1, padx=6, pady=3, wraplength=420).pack()
        self.tip.wm_geometry(f"+{self.widget.winfo_rootx()}+{self.widget.winfo_rooty() + self.widget.winfo_height() + 2}")

    def _leave(self, _event) -> None:
        if self.wait is not None:
            self.widget.after_cancel(self.wait)
            self.wait = None
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


# The columns of a part's first line: (key, heading, hint or None). The wide box (words) is the second line.
COLUMNS = (("use", "사용", "끄면 이 파츠를 뺍니다 (목록에는 남습니다)."),
           ("build", "3D", "켜면 그리고 3D로 만듭니다. 끄면 분해도 목록에만 적습니다 (머리카락·안경·소품은 아직 3D로 만들지 못합니다)."),
           ("id", "번호", "파츠의 번호입니다. 그림 폴더(parts\\번호_이름)와 '다시 그릴 파츠'에 쓰입니다."),
           ("name_ko", "이름", "분해도에 적히는 한국어 이름."),
           ("kind", "종류", "어디에 입는 무엇인지. 입히는 자리와 길이 선택지가 이것으로 정해집니다."),
           ("layer", "겹", "겹치는 순서: 1 = 맨살 바로 위, 숫자가 클수록 바깥 (6 = 가장 바깥, 9 = 3D로 만들지 않는 것)."),
           ("short", "짧은 이름 (영어)", "영어 한두 단어 (예: jacket). 다른 파츠를 그릴 때 '이건 그리지 마(no jacket)'라고 말하는 데 씁니다."),
           ("side", "좌우", SIDE_HINT + ". 한쪽에만 있는 파츠용입니다. 그림 모델은 좌우를 다르게 못 그리므로 양쪽에 그린 뒤 그쪽만 남깁니다. "
            "좌우가 다른 양말 같은 것은 '복제'로 파츠 두 개(오른쪽만 + 왼쪽만)를 만드세요."),
           ("length", "길이", "그린 뒤 프로그램이 그 높이에서 잘라 맞춥니다 (그림 모델은 길이 말을 잘 안 듣습니다. 자르기만 하고 늘이지는 못합니다). "
            "장갑·양말·신발은 손끝·발끝에서 그 높이까지, 영어 설명에 sleeve·armband·upper arm 이 있는 것(소매, 팔 붕대)은 어깨에서 그 높이까지 남깁니다. '그대로' = 그린 대로."),
           ("colour", "색", "그대로 = 그린 색 그대로 / 원화에서 자동 = 원화에서 이 파츠의 색을 찾아 맞춤 / 색 고르기 = 그 색으로 (무늬와 명암은 남깁니다). "
            "옆의 색 칸을 누르면 고르고, 스포이트는 원화에서 찍습니다."),
           ("swatch", "", None), ("pick", "", None))
SPAN = len(COLUMNS)


class Editor:
    """The window: `window` is a Tk or Toplevel that is given over to it. `on_saved(redo words)` is called after each save."""

    def __init__(self, window, plan: Plan, on_saved=None):
        self.window, self.plan, self.on_saved = window, plan, on_saved
        self.rows: list[dict] = []
        self.picking = None             # the row the eyedropper takes a colour for
        self.closed = False
        self._sash_job = self._line_job = None
        self.words_font = tkfont.Font(root=window, family="Segoe UI", size=10)
        self.small_font = tkfont.nametofont("TkDefaultFont", root=window).copy()
        self.small_font.configure(size=8)
        self.bold_font = tkfont.nametofont("TkDefaultFont", root=window).copy()
        self.bold_font.configure(weight="bold")
        self._build()
        self._fill()
        self._touch()

    # -- the frame of the window ------------------------------------------------------------------------

    def _build(self) -> None:
        window, plan = self.window, self.plan
        self.name = f"파츠 목록 고치기 — {plan.folder.name}"
        wide, high = min(1760, window.winfo_screenwidth() - 60), min(1000, window.winfo_screenheight() - 110)
        window.geometry(f"{wide}x{high}+{max((window.winfo_screenwidth() - wide) // 2, 0)}+{max((window.winfo_screenheight() - high) // 2 - 30, 0)}")
        window.minsize(980, 480)
        window.protocol("WM_DELETE_WINDOW", self.close)
        window.bind("<Control-s>", lambda event: self.save() and None)
        window.bind("<Escape>", lambda event: self._stop_pick())
        window.bind("<MouseWheel>", self._wheel)

        head = ttk.Frame(window, padding=(10, 8, 10, 4))
        head.pack(fill="x")
        ttk.Label(head, text="제목").pack(side="left")
        self.title_var = tk.StringVar(value=str(plan.data.get("title", "")))
        title = ttk.Entry(head, textvariable=self.title_var, width=26)
        title.pack(side="left", padx=(4, 16))
        Hint(title, "분해도 맨 위에 쓰는 제목입니다. 비워 두면 그림 파일 이름을 씁니다.")
        self.title_var.trace_add("write", lambda *_: self._top("title", self.title_var.get()))
        ttk.Label(head, text="마네킹 색").pack(side="left")
        self.key_box = ttk.Combobox(head, values=[KEY_KO[key] for key in KEYS], width=6, state="readonly")
        key = plan.data.get("key", "auto")
        self.key_box.set(KEY_KO.get(key, str(key)))
        self.key_box.pack(side="left", padx=(4, 6))
        self.key_box.bind("<<ComboboxSelected>>", lambda event: self._top("key", KEYS[self.key_box.current()]))
        self.key_box.bind("<MouseWheel>", self._wheel)
        ttk.Label(head, text="옷을 그려 보일 마네킹의 색. 의상에 없는 색이어야 옷만 깨끗이 잘립니다 (자동 = 원화에 가장 적은 색).",
                  foreground="#666").pack(side="left")

        foot = ttk.Frame(window, padding=(10, 4, 10, 8))
        foot.pack(side="bottom", fill="x")
        ttk.Button(foot, text="＋ 파츠 추가", command=self.add).pack(side="left")
        ttk.Button(foot, text="닫기", command=self.close).pack(side="right")
        self.save_button = ttk.Button(foot, text="저장 (Ctrl+S)", command=self.save)
        self.save_button.pack(side="right", padx=6)
        self.status = ttk.Label(foot, text="", foreground="#666")
        self.status.pack(side="left", padx=12, fill="x", expand=True)

        self.panes = ttk.Panedwindow(window, orient="horizontal")
        self.panes.pack(fill="both", expand=True, padx=10)
        left = ttk.Frame(self.panes)
        self.right = ttk.Frame(self.panes)
        self.panes.add(left, weight=0)
        self.panes.add(self.right, weight=1)

        tools = ttk.Frame(left)
        tools.pack(side="bottom", fill="x", pady=(4, 0))
        ttk.Button(tools, text="맞춤", width=5, command=lambda: self.view.fit()).pack(side="left")
        ttk.Button(tools, text="바탕색", width=6, command=lambda: self.view.next_back()).pack(side="left", padx=4)
        if (plan.folder / "plan_check.jpg").is_file():
            ttk.Button(tools, text="목록 확인 그림", command=lambda: os.startfile(plan.folder / "plan_check.jpg")).pack(side="left")
        ttk.Button(tools, text="다른 그림…", command=self._other_picture).pack(side="left", padx=4)
        self.view_hint = ttk.Label(left, text="", foreground="#666", wraplength=280, justify="left")
        self.view_hint.pack(side="bottom", fill="x", pady=(4, 0))
        self.view = PictureView(left, on_click=self._picked)
        self.view.canvas.pack(fill="both", expand=True)
        left.bind("<Configure>", lambda event: self.view_hint.configure(wraplength=max(event.width - 8, 120)))
        self._stop_pick()
        picture = str(plan.data.get("illustration") or "")
        if not picture:
            self.view.note = "이 목록에는 원화 경로가 없습니다.\n아래 '다른 그림…'으로 열 수 있습니다."
        elif not Path(picture).is_file() or not self.view.open(picture):
            self.view.note = f"원화를 열 수 없습니다:\n{picture}\n\n아래 '다른 그림…'으로 열 수 있습니다."
        self.view.draw()

        hint = ttk.Label(self.right, justify="left", foreground="#444",
                         text=f"{WORDS_HINT}\n{SIDE_HINT}. 좌우가 다른 파츠는 '복제'로 한 쌍을 만드세요. 칸 이름에 마우스를 올리면 설명이 나옵니다.")
        hint.pack(fill="x", padx=(10, 0), pady=(0, 4))
        self.right.bind("<Configure>", lambda event: hint.configure(wraplength=max(event.width - 24, 200)))
        self.header = tk.Frame(self.right, height=20)
        self.header.pack(fill="x", padx=(10, 0))
        self.headings = []
        for key, text, about in COLUMNS:
            label = ttk.Label(self.header, text=text, font=self.bold_font)
            if about:
                Hint(label, about)
            self.headings.append(label)
        ttk.Separator(self.right, orient="horizontal").pack(fill="x", padx=(10, 0))
        holder = ttk.Frame(self.right)
        holder.pack(fill="both", expand=True, padx=(10, 0))
        self.canvas = tk.Canvas(holder, highlightthickness=0, yscrollincrement=20)
        bar = ttk.Scrollbar(holder, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = ttk.Frame(self.canvas)
        inside = self.canvas.create_window(0, 0, anchor="nw", window=self.body)
        self.canvas.bind("<Configure>", lambda event: self.canvas.itemconfigure(inside, width=event.width))
        self.body.bind("<Configure>", lambda event: (self.canvas.configure(scrollregion=(0, 0, event.width, event.height)), self._line_up_soon()))
        self.body.columnconfigure(3, weight=2)
        self.body.columnconfigure(6, weight=2)
        self._sash_job = window.after(60, self._place_sash)
        window.bind("<Destroy>", self._gone, add="+")

    def _gone(self, event) -> None:
        """The window went away (also when the window it belongs to was closed): nothing of ours may run after it."""
        if event.widget is self.window:
            self.closed = True
            for job in (self._sash_job, self._line_job):
                if job is not None:
                    self.window.after_cancel(job)
            self._sash_job = self._line_job = None

    def _place_sash(self) -> None:
        """The picture gets what a standing figure fills at this height; the parts get the rest, and at least what their first line needs."""
        self._sash_job = None
        if self.closed:
            return
        self.window.update_idletasks()
        total, high = self.panes.winfo_width(), self.panes.winfo_height()
        first = self.rows[0] if self.rows else {}
        need = sum(max(label.winfo_reqwidth() + 6, first[key].winfo_reqwidth() + 4 if key in first else 0)
                   for (key, _, _), label in zip(COLUMNS, self.headings)) + 44      # + the scroll bar and the margins
        self.panes.sashpos(0, max(min(int(high * 0.62), total - need), 240))

    # -- the parts --------------------------------------------------------------------------------------

    def _fill(self, keep_view: bool = False) -> None:
        """Builds the blocks of all parts anew (after adding, copying, moving, deleting)."""
        self._stop_pick()
        at = self.canvas.yview()[0] if keep_view else 0.0
        for child in self.body.winfo_children():
            child.destroy()
        self.rows = []
        for index in range(len(self.plan.parts)):
            self.rows.append(self._row(index))
        for column, label in enumerate(self.headings):
            self.body.columnconfigure(column, minsize=label.winfo_reqwidth() + 6)
        self.window.update_idletasks()
        self.canvas.yview_moveto(at)
        self._line_up_soon()

    def _line_up_soon(self) -> None:
        """Once the columns have their new widths (the frame hears of its size before they do)."""
        if self._line_job is None and not self.closed:
            self._line_job = self.window.after_idle(self._line_up)

    def _line_up(self) -> None:
        """Puts the headings above their columns and wraps the notes to the width there is."""
        self._line_job = None
        if not self.rows or self.closed:
            return
        for column, label in enumerate(self.headings):
            x = self.body.grid_bbox(column, 0)[0]
            label.place(x=x + 2, y=0)
        box = self.body.grid_bbox(3, 0, SPAN - 1, 0)
        for row in self.rows:
            if row.get("notes") is not None:
                row["notes"].configure(wraplength=max(box[2] - 130, 200))

    def _guard(self, widget):
        """The wheel over a box or list scrolls the parts instead of changing what the box says."""
        widget.bind("<MouseWheel>", self._wheel)
        return widget

    def _row(self, index: int) -> dict:
        plan, body, part = self.plan, self.body, self.plan.parts[index]
        line, row = index * 4, {}
        pad = {"padx": 2, "pady": (5, 1)}

        use = tk.BooleanVar(value=plan.get(index, "use"))
        row["use"] = ttk.Checkbutton(body, variable=use, command=lambda: self._set(index, "use", use.get()))
        row["use"].grid(row=line, column=0, **pad)
        build = tk.BooleanVar(value=plan.get(index, "build"))
        row["build"] = ttk.Checkbutton(body, variable=build, command=lambda: self._set(index, "build", build.get()))
        row["build"].grid(row=line, column=1, **pad)
        row["use_var"], row["build_var"] = use, build
        row["id"] = ttk.Label(body, text=str(part.get("id") or "?"), font=self.bold_font, foreground="#c81e2d" if part.get("check") else "")
        row["id"].grid(row=line, column=2, **pad)

        name = tk.StringVar(value=str(part.get("name_ko", "")))
        row["name_ko"] = ttk.Entry(body, textvariable=name, width=15)
        row["name_ko"].grid(row=line, column=3, sticky="ew", **pad)
        name.trace_add("write", lambda *_: self._set(index, "name_ko", name.get().strip()))
        row["name_var"] = name

        kind = self._guard(ttk.Combobox(body, values=[KIND_KO[each] for each in KINDS], width=11, state="readonly", height=len(KINDS)))
        kind.set(KIND_KO.get(part.get("kind"), str(part.get("kind", ""))))
        kind.grid(row=line, column=4, **pad)
        kind.bind("<<ComboboxSelected>>", lambda event: self._kind(index, KINDS[kind.current()]))
        row["kind"] = kind

        layer = tk.StringVar(value="" if part.get("layer") is None else str(part["layer"]))
        row["layer"] = self._guard(ttk.Spinbox(body, from_=1, to=9, width=2, textvariable=layer))
        row["layer"].grid(row=line, column=5, **pad)
        layer.trace_add("write", lambda *_: layer.get().strip().isdigit() and self._set(index, "layer", int(layer.get())))
        row["layer_var"] = layer

        short = tk.StringVar(value=str(part.get("short", "")))
        row["short"] = ttk.Entry(body, textvariable=short, width=13)
        row["short"].grid(row=line, column=6, sticky="ew", **pad)
        short.trace_add("write", lambda *_: self._set(index, "short", short.get().strip()))
        row["short_var"] = short

        side = self._guard(ttk.Combobox(body, values=[SIDE_KO[each] for each in SIDES], width=7, state="readonly"))
        side.set(SIDE_KO.get(plan.get(index, "side"), str(plan.get(index, "side"))))
        side.grid(row=line, column=7, **pad)
        side.bind("<<ComboboxSelected>>", lambda event: self._set(index, "side", SIDES[side.current()]))
        row["side"] = side

        length = self._guard(ttk.Combobox(body, width=9, state="readonly"))
        length.grid(row=line, column=8, **pad)
        length.bind("<<ComboboxSelected>>", lambda event: self._length(index))
        row["length"] = length

        colour = self._guard(ttk.Combobox(body, values=[SAME, COLOUR_AUTO, COLOUR_CHOOSE], width=12, state="readonly"))
        colour.grid(row=line, column=9, **pad)
        colour.bind("<<ComboboxSelected>>", lambda event: self._colour_chosen(index))
        row["colour"] = colour
        row["swatch"] = tk.Label(body, width=3, relief="solid", borderwidth=1, cursor="hand2")
        row["swatch"].grid(row=line, column=10, sticky="ns", padx=2, pady=(6, 2))
        row["swatch"].bind("<Button-1>", lambda event: self._choose(index))
        row["pick"] = ttk.Button(body, text="스포이트", width=8, command=lambda: self._pick(index))
        row["pick"].grid(row=line, column=11, **pad)

        ttk.Label(body, text="영어 설명", foreground="#666").grid(row=line + 1, column=0, columnspan=3, sticky="ne", padx=2, pady=(3, 0))
        words = self._guard(tk.Text(body, height=2, width=30, wrap="word", undo=True, font=self.words_font, relief="solid", borderwidth=1,
                                    highlightthickness=1, highlightbackground="#c8ccd4", highlightcolor="#3b82f6", padx=4, pady=2))
        words.insert("1.0", str(part.get("words", "")))
        words.edit_reset()
        words.edit_modified(False)
        words.grid(row=line + 1, column=3, columnspan=6, sticky="ew", padx=2, pady=1)
        words.bind("<<Modified>>", lambda event: self._words(index))
        words.bind("<Configure>", lambda event: self._fit_words(words))
        words.bind("<Return>", lambda event: "break")       # one phrase: no line breaks
        words.bind("<Tab>", lambda event: (event.widget.tk_focusNext().focus_set(), "break")[1])
        words.bind("<Shift-Tab>", lambda event: (event.widget.tk_focusPrev().focus_set(), "break")[1])
        row["words"] = words

        acts = ttk.Frame(body)
        acts.grid(row=line + 1, column=9, columnspan=3, sticky="ne", padx=2, pady=1)
        for text, key, command in (("위", "up", lambda: self.move(index, -1)), ("아래", "down", lambda: self.move(index, 1)),
                                   ("복제", "copy", lambda: self.duplicate(index)), ("삭제", "delete", lambda: self.delete(index))):
            row[key] = ttk.Button(acts, text=text, width=4, command=command)
            row[key].pack(side="left", padx=(0, 2))
        if index == 0:
            row["up"].state(["disabled"])
        if index == len(plan.parts) - 1:
            row["down"].state(["disabled"])
        Hint(row["copy"], "바로 아래에 같은 내용으로 새 번호의 파츠를 만듭니다. 양쪽에 입는 파츠였다면 오른쪽만/왼쪽만 한 쌍이 됩니다.")

        row["notes"] = None
        notes = [str(note) for note in part.get("notes") or [] if str(note).strip()] if isinstance(part.get("notes"), list) else []
        before = part.get("words_tagger")       # what the tagger had written before the describer model rewrote "words"
        if isinstance(before, str) and before.strip() and before.strip() != str(part.get("words", "")).strip():
            notes.append("태거의 원래 설명: " + before.strip())
        if notes or part.get("check"):
            extra = ttk.Frame(body)
            extra.grid(row=line + 2, column=3, columnspan=SPAN - 3, sticky="w", padx=2)
            if part.get("check"):
                check = tk.BooleanVar(value=True)
                box = ttk.Checkbutton(extra, text="확인 필요", variable=check, command=lambda: self._set(index, "check", check.get()))
                box.pack(side="left", padx=(0, 6))
                Hint(box, "태그만으로는 확실하지 않았던 파츠입니다. 원화와 견주어 고친 뒤 끄면 됩니다.")
                row["check_var"] = check
            row["notes"] = ttk.Label(extra, text=" / ".join(notes), foreground="#8a5a00", font=self.small_font, justify="left", wraplength=600)
            row["notes"].pack(side="left")
        ttk.Separator(body, orient="horizontal").grid(row=line + 3, column=0, columnspan=SPAN, sticky="ew", pady=(5, 0))

        self._show_length(row, index)
        self._show_colour(row, index)
        return row

    def _fit_words(self, words) -> None:
        """As many lines as the phrase takes at this width, two at least: nothing of it is hidden."""
        try:
            lines = words.count("1.0", "end", "displaylines")
        except tk.TclError:
            return
        lines = lines[0] if isinstance(lines, tuple) else lines or 1
        want = min(max(int(lines), 2), 9)
        if int(words.cget("height")) != want:
            words.configure(height=want)

    def _show_length(self, row: dict, index: int) -> None:
        kind, value = self.plan.parts[index].get("kind"), self.plan.get(index, "length")
        choices = LENGTHS.get(kind, ())
        row["length"].configure(values=[SAME] + [LENGTH_KO[each] for each in choices], state="readonly" if choices else "disabled")
        row["length"].set(SAME if value is None else LENGTH_KO.get(value, str(value)) if value in choices else str(value))

    def _show_colour(self, row: dict, index: int) -> None:
        value = self.plan.get(index, "colour")
        row["colour"].set(SAME if value == "keep" else COLOUR_AUTO if value == "auto" else str(value))
        plain = self.window.cget("background")
        row["swatch"].configure(background=value if isinstance(value, str) and _HEX.match(value) else plain)

    # -- what the widgets do ----------------------------------------------------------------------------

    def _set(self, index: int, key: str, value) -> None:
        self.plan.set(index, key, value)
        self._touch()

    def _top(self, key: str, value) -> None:
        self.plan.set_top(key, value)
        self._touch()

    def _words(self, index: int) -> None:
        words = self.rows[index]["words"] if index < len(self.rows) else None
        if words is None or not words.edit_modified():
            return
        self.plan.set(index, "words", " ".join(words.get("1.0", "end").split()))
        words.edit_modified(False)
        self._fit_words(words)
        self._touch()

    def _kind(self, index: int, kind: str) -> None:
        self._set(index, "kind", kind)
        self._show_length(self.rows[index], index)

    def _length(self, index: int) -> None:
        at = self.rows[index]["length"].current()
        choices = LENGTHS.get(self.plan.parts[index].get("kind"), ())
        if 0 <= at <= len(choices):
            self._set(index, "length", None if at == 0 else choices[at - 1])

    def _colour_chosen(self, index: int) -> None:
        said = self.rows[index]["colour"].get()
        if said == COLOUR_CHOOSE:
            self._show_colour(self.rows[index], index)      # back to what it was until a colour is really chosen
            self._choose(index)
            return
        self._set(index, "colour", "keep" if said == SAME else "auto")
        self._show_colour(self.rows[index], index)

    def _choose(self, index: int) -> None:
        now = self.plan.get(index, "colour")
        chosen = colorchooser.askcolor(color=now if isinstance(now, str) and _HEX.match(now) else None, parent=self.window,
                                       title=f"{self.plan.label(index)}의 색")
        if chosen and chosen[1]:
            self._set(index, "colour", str(chosen[1]).lower())
            self._show_colour(self.rows[index], index)

    def _pick(self, index: int) -> None:
        if self.view.image is None:
            messagebox.showinfo("kk2vrc", "원화가 열려 있지 않습니다. 왼쪽 아래 '다른 그림…'으로 먼저 여세요.", parent=self.window)
            return
        self.picking = index
        self.view.canvas.configure(cursor="tcross")
        self.view_hint.configure(text=f"스포이트: {self.plan.label(index)}의 색을 가져올 곳을 원화에서 클릭하세요 (Esc: 취소). 휠로 확대해서 찍으면 정확합니다.",
                                 foreground="#1d4ed8")

    def _stop_pick(self) -> None:
        self.picking = None
        self.view.canvas.configure(cursor="hand2")
        self.view_hint.configure(text="휠: 확대·축소 · 끌기: 이동 · 두 번 클릭: 전체 보기", foreground="#666")

    def _picked(self, x: float, y: float) -> bool:
        """A click on the picture: taken when the eyedropper is waiting for it."""
        if self.picking is None:
            return False
        colour = self.view.colour_at(x, y)
        if colour is None:
            self.view_hint.configure(text="그림 바깥이거나 비치는 곳입니다. 옷 위를 클릭하세요 (Esc: 취소).")
            return True
        index = self.picking
        self._stop_pick()
        self._set(index, "colour", colour)
        self._show_colour(self.rows[index], index)
        return True

    def _other_picture(self) -> None:
        path = filedialog.askopenfilename(parent=self.window, filetypes=[("그림", "*.png *.jpg *.jpeg *.webp")])
        if path and not self.view.open(path):
            messagebox.showinfo("kk2vrc", f"그림을 열 수 없습니다: {path}", parent=self.window)

    def _wheel(self, event):
        try:
            under = self.window.winfo_containing(event.x_root, event.y_root)
        except (KeyError, tk.TclError):
            under = None
        while under is not None and under not in (self.view.canvas, self.right, self.window):
            under = under.master
        if under is self.view.canvas:
            self.view.wheel(event)
        elif under is self.right and self.body.winfo_height() > self.canvas.winfo_height():
            self.canvas.yview_scroll(-3 if event.delta > 0 else 3, "units")
        return "break"

    def _sync(self) -> None:
        for index in range(len(self.rows)):
            self._words(index)

    def _touch(self) -> None:
        dirty = self.plan.dirty()
        self.window.title(("● " if dirty else "") + self.name)
        if dirty:
            self.status.configure(text="저장하지 않은 변경이 있습니다.", foreground="#b45309")
        elif "않은" in str(self.status.cget("text")):
            self.status.configure(text="", foreground="#666")

    def show(self, index: int, field: str = "words") -> None:
        """Scrolls to a part and puts the cursor into one of its boxes."""
        if not 0 <= index < len(self.rows):
            return
        self.window.update_idletasks()
        top = self.rows[index]["use"].winfo_y() - 6
        self.canvas.yview_moveto(max(top, 0) / max(self.body.winfo_height(), 1))
        target = self.rows[index].get(field if field != "id" else "name_ko")
        if target is not None:
            target.focus_set()

    def add(self) -> None:
        self._sync()
        index = self.plan.add()
        self._fill(keep_view=True)
        self._touch()
        self.show(index, "name_ko")

    def duplicate(self, index: int) -> None:
        self._sync()
        new = self.plan.duplicate(index)
        self._fill(keep_view=True)
        self._touch()
        self.rows[new]["words"].focus_set()

    def move(self, index: int, step: int) -> None:
        self._sync()
        if self.plan.move(index, step) != index:
            self._fill(keep_view=True)
            self._touch()

    def delete(self, index: int) -> None:
        self._sync()
        if not messagebox.askyesno("kk2vrc", f"{self.plan.label(index)}를 목록에서 지울까요?\n(이번만 빼려면 지우지 말고 '사용'을 끄세요.)",
                                   default="no", parent=self.window):
            return
        self.plan.delete(index)
        self._fill(keep_view=True)
        self._touch()

    def save(self) -> bool:
        self._sync()
        plan = self.plan
        errors = plan.validate()
        if errors and all(field == "id" for _, field, _ in errors):
            if messagebox.askyesno("kk2vrc", "번호가 잘못된 파츠가 있습니다:\n\n" + "\n".join(message for _, _, message in errors[:8])
                                   + "\n\n이 파츠들에 새 번호를 줄까요?", parent=self.window):
                plan.renumber()
                self._fill(keep_view=True)
                errors = plan.validate()
        if errors:
            more = f"\n… 외 {len(errors) - 8}건" if len(errors) > 8 else ""
            messagebox.showerror("kk2vrc — 저장하지 않았습니다", "고칠 곳이 있습니다:\n\n" + "\n".join(message for _, _, message in errors[:8]) + more,
                                 parent=self.window)
            if errors[0][0] >= 0:
                self.show(errors[0][0], errors[0][1])
            self._touch()
            return False
        if plan.changed_outside() and not messagebox.askyesno(
                "kk2vrc", f"{PLAN_FILE} 이 이 창을 연 뒤에 바깥에서 바뀌었습니다.\n이 창의 내용으로 덮어쓸까요?", default="no", parent=self.window):
            return False
        try:
            again = plan.save()
        except (OSError, PlanError) as error:
            messagebox.showerror("kk2vrc — 저장하지 못했습니다", str(error), parent=self.window)
            return False
        self._touch()
        self.status.configure(text=f"저장했습니다 ({time.strftime('%H:%M:%S')}). 창을 열었을 때의 파일은 {BACKUP_FILE} 로 남아 있습니다."
                              + (f" 다시 그릴 것: {', '.join(again)}" if again else ""), foreground="#15803d")
        if self.on_saved:
            self.on_saved(again)
        return True

    def close(self) -> None:
        self._sync()
        if self.plan.dirty():
            answer = messagebox.askyesnocancel("kk2vrc", "저장하지 않은 변경이 있습니다. 저장하고 닫을까요?", parent=self.window)
            if answer is None or (answer and not self.save()):
                return
        self.closed = True
        self.window.destroy()

    def alive(self) -> bool:
        return not self.closed and bool(self.window.winfo_exists())


def open_editor(parent, folder, on_saved=None):
    """Opens the editor for a sheet folder as a window of `parent`. Returns the Editor, or None when there is no list to open (the user is told)."""
    try:
        plan = Plan(folder)
    except (OSError, PlanError) as error:
        messagebox.showinfo("kk2vrc", str(error), parent=parent)
        return None
    return Editor(tk.Toplevel(parent), plan, on_saved)


def main(arguments=None) -> int:
    arguments = sys.argv[1:] if arguments is None else arguments
    if len(arguments) != 1:
        print("python -m kk2vrc.gui_parts <시트 폴더>   (parts_plan.json 이 있는 폴더)")
        return 2
    try:
        plan = Plan(arguments[0])
    except (OSError, PlanError) as error:
        print(f"FAILED  {error}")
        return 1
    root = tk.Tk()
    Editor(root, plan)
    root.mainloop()
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
