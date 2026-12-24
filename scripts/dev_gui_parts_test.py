"""Developer check of the parts list editor (kk2vrc\\gui_parts.py), without a person.

    python scripts\\dev_gui_parts_test.py            everything
    python scripts\\dev_gui_parts_test.py --no-shots  without the visible windows (nothing appears on the screen)

The three example lists are COPIED from work\\parts_pipeline\\final to work\\gui_parts_test\\<name>\\; nothing is
written anywhere else. 1) the file alone (gui_parts.Plan): an untouched list is written back byte for byte, edits
come out right, keys the editor does not know survive in their places. 2) the window, not shown: the same through
its boxes and buttons. 3) the window, shown for about a second each: pictures to work\\gui_parts_test\\editor_*.png.
"""
import json
import shutil
import sys
import time
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from kk2vrc import gui_parts as g  # noqa: E402

SOURCE = ROOT / "work" / "parts_pipeline" / "final"
WORK = ROOT / "work" / "gui_parts_test"
NAMES = ("sample_a", "sample_b", "sample_c")
count = {"pass": 0, "fail": 0}


def ok(condition, what: str) -> bool:
    count["pass" if condition else "fail"] += 1
    print(("  ok    " if condition else "  FAIL  ") + what)
    return bool(condition)


def fresh(name: str, case: str = "") -> Path:
    """A copy of an example list to work on (with plan_check.jpg, so that its button is there)."""
    folder = WORK / (name + ("_" + case if case else ""))
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for file in ("parts_plan.json", "plan_check.jpg"):
        if (SOURCE / name / file).is_file():
            shutil.copyfile(SOURCE / name / file, folder / file)
    return folder


def read(folder: Path) -> dict:
    return json.loads((folder / "parts_plan.json").read_text(encoding="utf-8"))


def pump(window, seconds: float = 0.0) -> None:
    end = time.time() + seconds
    window.update()
    while time.time() < end:
        window.update()
        time.sleep(0.02)


def tables() -> None:
    print("tables")
    try:
        from kk2vrc import parts
        ok(tuple(parts.KINDS) == g.KINDS, "KINDS is parts.KINDS")
    except ImportError as error:
        print(f"  skip  parts.KINDS ({error})")
    try:
        from kk2vrc import klein
        ok(set(g.KEYS) == {"auto", "grey", *klein.KEYS}, "KEYS is auto, grey and klein.KEYS")
    except ImportError as error:
        print(f"  skip  klein.KEYS ({error})")
    ok(set(g.KIND_KO) == set(g.KINDS) and set(g.KEY_KO) == set(g.KEYS) and set(g.SIDE_KO) == set(g.SIDES), "every choice has its Korean word")
    ok(all(length in g.LENGTH_KO for lengths in g.LENGTHS.values() for length in lengths) and set(g.LENGTHS) <= set(g.KINDS), "every length has its Korean word")


def file_alone(name: str) -> None:
    print(f"file alone: {name}")
    folder = fresh(name)
    before = (folder / "parts_plan.json").read_bytes()
    plan = g.Plan(folder)
    ok(not plan.dirty() and plan.validate() == [], "loads clean, nothing to correct")
    ok(plan.save() == [], "saved untouched: nothing to draw again")
    ok((folder / "parts_plan.json").read_bytes() == before, f"untouched list written back byte for byte ({len(before)} bytes)")
    ok((folder / "parts_plan.json.bak").read_bytes() == before, "parts_plan.json.bak is the file as it was")
    ok(not (folder / "parts_plan.json.writing").exists(), "no half-written file left")

    # words, side, length, colour
    was = json.loads(before.decode("utf-8"))
    kinds = [part["kind"] for part in plan.parts]
    glove, leg = kinds.index("gloves"), kinds.index("legwear")
    spare = next(index for index in range(len(kinds)) if index not in (0, 1, glove, leg))
    plan.set(0, "words", "long black scarf, white cuffs")
    plan.set(glove, "side", "left")
    plan.set(glove, "length", "wrist")
    plan.set(leg, "length", "thigh")
    plan.set(leg, "colour", "#1a2b3c")
    plan.set(1, "colour", "auto")
    plan.set(1, "side", "both")         # the default, and the key was not there: not written
    plan.set(spare, "side", "right")
    plan.set(spare, "side", "both")     # said and taken back: as if never said
    ok(plan.dirty(), "edits make it unsaved")
    again = plan.save()
    now = read(folder)
    ok(again == [was["parts"][0]["id"]], f"save names the part to draw again: {again} (new words; side, length and colour are applied without drawing)")
    ok(now["parts"][0]["words"] == "long black scarf, white cuffs", "words written")
    ok(now["parts"][glove]["side"] == "left" and now["parts"][glove]["length"] == "wrist", "side and length written (gloves: left, wrist)")
    ok(now["parts"][leg]["length"] == "thigh" and now["parts"][leg]["colour"] == "#1a2b3c", "length and colour written (legwear: thigh, #1a2b3c)")
    ok(now["parts"][1]["colour"] == "auto" and "side" not in now["parts"][1] and "side" not in now["parts"][spare], "colour auto written; default side not written")
    ok(list(now["parts"][glove])[:7] == ["id", "kind", "words", "short", "name_ko", "side", "length"], "new keys stand behind name_ko, in the order side, length, colour")
    for part in now["parts"]:
        for key in ("side", "length", "colour"):
            part.pop(key, None)
    now["parts"][0]["words"] = was["parts"][0]["words"]
    ok(json.dumps(now, ensure_ascii=False) == json.dumps(was, ensure_ascii=False), "nothing else changed (same keys, same order, same values)")
    ok((folder / "parts_plan.json.bak").read_bytes() == before, "the backup is still the file as it was when opened (one backup per sitting)")

    # a kind that cannot have the length loses it
    plan.set(glove, "kind", "legwear")
    ok(plan.get(glove, "length") is None, "gloves -> legwear: 'wrist' is dropped")
    plan.set(glove, "kind", "gloves")

    # duplicate, reorder, delete, add
    ids = [part["id"] for part in plan.parts]
    top = max(int(number) for number in ids)
    at = plan.duplicate(leg)
    ok(at == leg + 1 and plan.parts[at]["id"] == f"{top + 1:02d}", f"copy stands below with the next free number ({plan.parts[at]['id']})")
    ok(plan.parts[leg]["side"] == "right" and plan.parts[at]["side"] == "left", "a both-sides part becomes a right / left pair")
    ok(plan.parts[at]["words"] == plan.parts[leg]["words"] and plan.parts[at]["tags"] is not plan.parts[leg]["tags"], "the copy is a copy, not the same lists")
    glove += glove > leg
    again_at = plan.duplicate(glove)        # the glove is "left" already
    ok(plan.parts[again_at]["side"] == "right" and plan.parts[glove]["side"] == "left" and plan.parts[again_at]["id"] == f"{top + 2:02d}",
       "the copy of a left part is the right one; the original keeps its side")
    order = [part["id"] for part in plan.parts]
    ok(plan.move(0, -1) == 0 and plan.move(len(order) - 1, 1) == len(order) - 1, "the first cannot go up, the last cannot go down")
    ok(plan.move(0, 1) == 1 and [part["id"] for part in plan.parts][:2] == [order[1], order[0]], "reorder: first and second change places, numbers stay with their parts")
    gone = plan.parts[2]["id"]
    plan.delete(2)
    ok(gone not in [part["id"] for part in plan.parts] and len(plan.parts) == len(order) - 1, f"delete: part {gone} is gone")
    new = plan.add()
    ok(plan.parts[new]["id"] == f"{top + 3:02d}" and new == len(plan.parts) - 1, f"add: at the end, number {plan.parts[new]['id']} (a deleted number is not given again)")
    errors = plan.validate()
    ok({(index, field) for index, field, _ in errors} == {(new, "words"), (new, "short")} and all(f"{new + 1}번째" in text for _, _, text in errors),
       "an empty new part: words and short are asked for, the row is named")
    plan.set(new, "words", "red striped ribbon bow at the neck")
    plan.set(new, "short", "ribbon")
    plan.set(new, "kind", "neckwear")
    plan.save()
    now = read(folder)
    ok([part["id"] for part in now["parts"]] == [part["id"] for part in plan.parts] and len(len_ids := {part["id"] for part in now["parts"]}) == len(now["parts"]),
       f"written in the new order, numbers unique ({len(len_ids)} parts)")
    ok(len(had := g.Plan(folder).had) == len(now["parts"]) and not g.Plan(folder).dirty(), "what was written loads again clean")
    try:
        from kk2vrc import parts_gen
        data = parts_gen.read_plan(folder)
        ok(len(data["parts"]) == len(had) and data["parts"][-1].get("layer") and data["parts"][-1].get("slug"),
           "parts_gen.read_plan accepts the result and gives the new part its layer and folder name")
    except RuntimeError as error:
        ok(False, f"parts_gen.read_plan accepts the result ({error})")
    except Exception as error:  # noqa: BLE001 - parts_gen is being worked on by someone else while this runs
        print(f"  skip  parts_gen.read_plan could not be asked ({type(error).__name__}: {error})")


def unknown_keys() -> None:
    print("keys the editor does not know, other line ends")
    folder = fresh("sample_c", "unknown")
    data = read(folder)
    data = {"version": data["version"], "future_top": {"a": [1, 2, {"b": None}]}, **{key: value for key, value in data.items() if key != "version"}, "last": 3.5}
    data["parts"][0] = {"zz_first": "x", **data["parts"][0], "pose": {"arm": "down"}}
    data["parts"][3]["side"] = "both"               # said outright in the file: stays said
    data["parts"][3]["length"] = None
    data["parts"][5].update(side="left", length="mid-thigh", colour="#ABCDEF")       # a length this editor has no word for
    text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    (folder / "parts_plan.json").write_bytes(text.encode("utf-8"))                   # LF, and a line end at the end
    before = (folder / "parts_plan.json").read_bytes()
    plan = g.Plan(folder)
    plan.save()
    ok((folder / "parts_plan.json").read_bytes() == before, "LF file with unknown keys: untouched save is byte for byte the same")
    plan.set(5, "words", "sheer grey stockings")
    plan.set(0, "side", "right")
    plan.set_top("title", "새 제목")
    plan.set_top("key", "magenta")
    ok(plan.save() == ["turnaround"], "a new mannequin colour asks for the turnaround again")
    now = read(folder)
    ok(list(now) == list(data) and now["future_top"] == data["future_top"] and now["last"] == 3.5, "unknown top-level keys: there, same order")
    ok(list(now["parts"][0]) == ["zz_first", "id", "kind", "words", "short", "name_ko", "side"] + list(data["parts"][0])[6:] and now["parts"][0]["pose"] == {"arm": "down"},
       "unknown part keys: there, same order, the new side behind name_ko")
    ok(now["parts"][5]["length"] == "mid-thigh" and now["parts"][5]["colour"] == "#ABCDEF" and now["parts"][3]["side"] == "both"
       and "length" in now["parts"][3] and now["parts"][3]["length"] is None, "values said in the file stay as written (unknown length, upper-case colour, explicit defaults)")
    ok(b"\r\n" not in (folder / "parts_plan.json").read_bytes() and (folder / "parts_plan.json").read_bytes().endswith(b"}\n"), "line ends stay LF, the last line end stays")
    ok(now["title"] == "새 제목" and now["key"] == "magenta", "title and key written")

    print("lists that are wrong")
    folder = fresh("sample_a", "wrong")
    data = read(folder)
    data["parts"][1]["id"] = "01"
    data["parts"][2]["id"] = "3"
    data["parts"][3]["words"] = "  "
    data["parts"][4]["short"] = ""
    data["parts"][5]["words"] = ""          # hair: not built
    data["parts"][6]["kind"] = "hat"
    (folder / "parts_plan.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    plan = g.Plan(folder)
    found = {(index, field) for index, field, _ in plan.validate()}
    ok(found == {(1, "id"), (2, "id"), (3, "words"), (4, "short"), (5, "words"), (6, "kind")}, f"each fault found with its row: {sorted(found)}")
    try:
        plan.save()
        ok(False, "a wrong list is not written")
    except g.PlanError as error:
        ok("2번째 파츠" in str(error) and not (folder / "parts_plan.json.bak").exists(), "a wrong list is not written, and the message names the rows")
    ok(plan.renumber() == [1, 2] and len({part["id"] for part in plan.parts}) == len(plan.parts) and all(len(part["id"]) == 2 for part in plan.parts),
       f"renumber gives the two parts free numbers: {[part['id'] for part in plan.parts]}")
    for name, content in (("missing", None), ("broken", b"{\"parts\": [,]}"), ("noparts", b"{\"title\": 1}")):
        folder = WORK / ("sample_a_" + name)
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        if content is not None:
            (folder / "parts_plan.json").write_bytes(content)
        try:
            g.Plan(folder)
            ok(False, f"{name}: refused")
        except g.PlanError as error:
            ok("parts_plan.json" in str(error), f"{name} file: refused with a sentence ({str(error)[-40:]})")


class Answers:
    """The message boxes need a person: here they are answered and what they asked is kept."""

    def __init__(self):
        self.asked, self.yes = [], True
        for name in ("askyesno", "askyesnocancel", "showerror", "showinfo"):
            setattr(g.messagebox, name, lambda title, text="", _name=name, **_: self.asked.append((_name, text)) or (self.yes if _name.startswith("ask") else None))
        g.colorchooser.askcolor = lambda **_: ((18, 52, 86), "#123456")


def window_hidden(name: str, answers: Answers) -> None:
    print(f"window, not shown: {name}")
    folder = fresh(name, "window")
    before = (folder / "parts_plan.json").read_bytes()
    root = tk.Tk()
    root.withdraw()
    saved = []
    try:
        editor = g.open_editor(root, folder, on_saved=saved.append)
        editor.window.withdraw()
        pump(root)
        ok(len(editor.rows) == len(editor.plan.parts) and not editor.plan.dirty(), f"{len(editor.rows)} parts shown, nothing changed by showing them")
        ok(editor.save() and (folder / "parts_plan.json").read_bytes() == before and saved == [[]], "save without edits: the file is byte for byte the same")

        kinds = [part["kind"] for part in editor.plan.parts]
        glove, leg = kinds.index("gloves"), kinds.index("legwear")
        row = editor.rows[glove]
        row["words"].delete("1.0", "end")
        row["words"].insert("1.0", "short black\nwrist-length   gloves with white cuffs")
        row["side"].current(1)
        row["side"].event_generate("<<ComboboxSelected>>")
        ok(list(row["length"].cget("values")) == [g.SAME] + [g.LENGTH_KO[each] for each in g.ARM], "gloves: the lengths offered are those of an arm")
        row["length"].current(1)
        row["length"].event_generate("<<ComboboxSelected>>")
        ok(list(editor.rows[leg]["length"].cget("values")) == [g.SAME] + [g.LENGTH_KO[each] for each in g.LEG], "legwear: the lengths offered are those of a leg")
        loose = kinds.index("accessory")
        ok(len(editor.rows[loose]["length"].cget("values")) == 9, "accessory: arm and leg lengths (it may sit on either)")
        ok(str(editor.rows[0]["length"].cget("state")) == "disabled", f"{kinds[0]}: no length to choose")
        editor.rows[leg]["colour"].current(2)       # "색 고르기…" -> the colour chooser (answered #123456)
        editor.rows[leg]["colour"].event_generate("<<ComboboxSelected>>")
        editor.rows[0]["colour"].current(1)
        editor.rows[0]["colour"].event_generate("<<ComboboxSelected>>")
        editor.rows[1]["name_var"].set("새 이름")
        editor.rows[1]["short_var"].set("thing")
        editor.rows[1]["layer_var"].set("4")
        editor.rows[2]["use"].invoke()
        editor.rows[2]["build"].invoke()
        editor.title_var.set("고친 제목")
        editor.key_box.current(g.KEYS.index("blue"))
        editor.key_box.event_generate("<<ComboboxSelected>>")
        pump(root)
        ok(editor.plan.dirty() and editor.window.title().startswith("●"), "edits through the boxes: the title shows it is unsaved")
        ok(editor.rows[leg]["colour"].get() == "#123456" and str(editor.rows[leg]["swatch"].cget("background")) == "#123456", "the chosen colour shows in the box and the swatch")
        ok(editor.save(), "saved")
        now, was = read(folder), json.loads(before.decode("utf-8"))
        part = now["parts"][glove]
        ok(part["words"] == "short black wrist-length gloves with white cuffs", "words: line breaks and runs of spaces become one space")
        ok(part["side"] == "left" and part["length"] == "wrist", "side 왼쪽만 -> left, length 손목까지 -> wrist")
        ok(now["parts"][leg]["colour"] == "#123456" and now["parts"][0]["colour"] == "auto", "colour: #123456 from the chooser, auto from the list")
        ok(now["parts"][1]["name_ko"] == "새 이름" and now["parts"][1]["short"] == "thing" and now["parts"][1]["layer"] == 4, "name, short and layer (a number, not text)")
        ok(now["parts"][2]["use"] is (not was["parts"][2]["use"]) and now["parts"][2]["build"] is (not was["parts"][2]["build"]), "use and build ticked over")
        ok(now["title"] == "고친 제목" and now["key"] == "blue", "title and mannequin colour")
        ok(saved[-1] == ["turnaround"], "the dialog is told: turnaround again (mannequin colour)")
        row = editor.rows[glove]
        row["words"].insert("end", " and a bow")
        pump(root)
        ok(editor.save() and saved[-1] == [was["parts"][glove]["id"]], f"words changed after that: the dialog is told to draw part {saved[-1]} again")

        # buttons of a row
        count_before = len(editor.rows)
        editor.rows[leg]["copy"].invoke()
        pump(root)
        ok(len(editor.rows) == count_before + 1 and editor.rows[leg]["side"].get() == "오른쪽만" and editor.rows[leg + 1]["side"].get() == "왼쪽만",
           "복제: a pair, 오른쪽만 above and 왼쪽만 below")
        ok(editor.rows[leg + 1]["id"].cget("text") == f"{max(int(p['id']) for p in was['parts']) + 1:02d}", "the copy shows the next free number")
        order = [part["id"] for part in editor.plan.parts]
        editor.rows[1]["up"].invoke()
        pump(root)
        ok([part["id"] for part in editor.plan.parts][:2] == [order[1], order[0]] and editor.rows[0]["id"].cget("text") == order[1], "위: the second part is first now")
        ok(str(editor.rows[0]["up"].state()) != "()" and "disabled" in editor.rows[0]["up"].state() and "disabled" in editor.rows[-1]["down"].state(), "the first has no 위, the last no 아래")
        answers.yes = False
        editor.rows[3]["delete"].invoke()
        ok(len(editor.rows) == count_before + 1, "삭제 answered no: nothing deleted")
        answers.yes = True
        gone = editor.plan.parts[3]["id"]
        editor.rows[3]["delete"].invoke()
        pump(root)
        ok(len(editor.rows) == count_before and gone not in [row["id"].cget("text") for row in editor.rows], f"삭제 answered yes: part {gone} is gone")
        editor.add()
        pump(root)
        answers.asked.clear()
        ok(not editor.save() and answers.asked and answers.asked[-1][0] == "showerror" and f"{len(editor.rows)}번째 파츠" in answers.asked[-1][1],
           "파츠 추가, then save: refused, the message names the row")
        last = editor.rows[-1]
        last["words"].insert("1.0", "small gold star clasp")
        last["short_var"].set("clasp")
        pump(root)
        ok(editor.save(), "filled in: saved")
        now = read(folder)
        ok([part["id"] for part in now["parts"]] == [part["id"] for part in editor.plan.parts] and now["parts"][-1]["words"] == "small gold star clasp", "the file has the rows as shown")
        ok((folder / "parts_plan.json.bak").read_bytes() == before, "parts_plan.json.bak is still the file from before the window opened")

        # closing with unsaved changes asks
        editor.rows[0]["name_var"].set("닫기 전에 고침")
        answers.asked.clear()
        answers.yes = None                  # 취소
        editor.close()
        ok(editor.alive() and answers.asked[-1][0] == "askyesnocancel", "close with unsaved changes asks; 취소 keeps the window")
        answers.yes = False                 # 아니요: close without saving
        editor.close()
        ok(not editor.alive() and read(folder)["parts"][0]["name_ko"] != "닫기 전에 고침", "아니요 closes without writing")
        answers.yes = True
        editor = g.open_editor(root, folder)
        editor.window.withdraw()
        editor.rows[0]["name_var"].set("닫으며 저장")
        editor.close()
        ok(not editor.alive() and read(folder)["parts"][0]["name_ko"] == "닫으며 저장", "예 saves and closes")
        answers.asked.clear()
        ok(g.open_editor(root, WORK / "sample_a_missing") is None and answers.asked[-1][0] == "showinfo", "a folder without a list: a sentence, no window")
    finally:
        root.destroy()


def window_shown(name: str, size=None, tag: str = "", scroll: float = 0.0) -> None:
    """The real window for about a second: a picture of it, the eyedropper on a pixel of the illustration."""
    from PIL import Image, ImageGrab
    folder = fresh(name, "shown")
    shot = WORK / f"editor_{name}{tag}.png"
    state = {}

    def check(root):
        editor = state["editor"]
        try:
            if size:
                root.geometry(f"{size[0]}x{size[1]}+0+0")
            root.lift()
            root.attributes("-topmost", True)
            pump(root, 0.3)
            editor._place_sash()
            if scroll:
                editor.canvas.yview_moveto(scroll)
            pump(root, 0.3)
            x, y, wide, high = root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height()
            # python.exe is not DPI aware: Tk counts in the pixels of a 100 % screen, the grab in real ones
            screen = ImageGrab.grab()
            real = screen.width / root.winfo_screenwidth()
            screen.crop((round(x * real), round(y * real), round((x + wide) * real), round((y + high) * real))).save(shot)
            state["real"] = real
            print(f"  shot  {shot}  (screen scale {real:.2f})  window {wide}x{high}, picture pane {editor.view.canvas.winfo_width()}x{editor.view.canvas.winfo_height()}, "
                  f"parts pane {editor.canvas.winfo_width()}x{editor.canvas.winfo_height()}, needs {editor.body.winfo_reqwidth()}x{editor.body.winfo_reqheight()}")
            ok(editor.body.winfo_reqwidth() <= editor.canvas.winfo_width(), "the parts fit the width of their pane (nothing cut off on the right)")
            ok(all(row["pick"].winfo_x() + row["pick"].winfo_width() <= editor.canvas.winfo_width() for row in editor.rows), "the last box of every row is inside the pane")
            lines = [row["words"].count("1.0", "end", "displaylines") for row in editor.rows]
            ok(all(int(row["words"].cget("height")) >= (line[0] if isinstance(line, tuple) else line or 1) for row, line in zip(editor.rows, lines)),
               "every words box is as tall as its text")
            view = editor.view
            if view.image is not None and not size:
                source = Image.open(editor.plan.data["illustration"]).convert("RGBA")
                spot = next((px, py) for py in range(source.height // 3, source.height, 7) for px in range(source.width // 3, source.width, 7)
                            if all(source.getpixel((px + dx, py + dy))[3] == 255 for dx in (-1, 0, 1) for dy in (-1, 0, 1)))
                around = [source.getpixel((spot[0] + dx, spot[1] + dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
                want = "#%02x%02x%02x" % tuple(round(sum(pixel[channel] for pixel in around) / 9) for channel in range(3))
                before = view.scale
                view.zoom(1000, (spot[0] + 0.5 - view.left) * view.scale, (spot[1] + 0.5 - view.top) * view.scale)     # as close as it goes: one pixel is many
                editor.rows[1]["pick"].invoke()
                at = (spot[0] + 0.5 - view.left) * view.scale, (spot[1] + 0.5 - view.top) * view.scale
                ok(view.scale == 16.0 and view.point(round(at[0]), round(at[1])) == spot and str(view.canvas.cget("cursor")) == "tcross",
                   f"zoomed in to 16x on pixel {spot}; 스포이트 pressed: the pointer over the picture is a cross")
                view.canvas.event_generate("<ButtonPress-1>", x=round(at[0]), y=round(at[1]))
                view.canvas.event_generate("<ButtonRelease-1>", x=round(at[0]), y=round(at[1]))
                pump(root)
                got = editor.plan.get(1, "colour")
                ok(got == want and editor.picking is None and editor.rows[1]["colour"].get() == got and str(editor.rows[1]["swatch"].cget("background")) == got,
                   f"eyedropper: a click there gives {got} (the illustration has {want}), shown in the box and the swatch")
                view.fit()
                view.zoom(1.25 ** 4, 100, 100)
                ok(view.scale > before * 2 and view.point(100, 100) is not None, f"wheel: zoom {before:.2f} -> {view.scale:.2f}, still on the picture")
                view.fit()
                ok(abs(view.scale - before) < 1e-6, "맞춤: back to the whole picture")
                editor.plan.set(1, "colour", "keep")
                # the wheel: over the picture it zooms, over the parts it scrolls them - also over a box, whose own wheel would change what it says
                canvas, box = view.canvas, editor.rows[2]["kind"]
                canvas.event_generate("<MouseWheel>", delta=120, rootx=canvas.winfo_rootx() + 80, rooty=canvas.winfo_rooty() + 80)
                pump(root)
                ok(view.scale > before * 1.2, "wheel over the picture zooms in")
                view.fit()
                said, top = box.get(), editor.canvas.yview()[0]
                box.event_generate("<MouseWheel>", delta=-120, rootx=box.winfo_rootx() + 20, rooty=box.winfo_rooty() + 8)
                pump(root)
                moved = editor.canvas.yview()[0] > top or editor.body.winfo_height() <= editor.canvas.winfo_height()
                ok(box.get() == said and moved and not editor.plan.dirty(), "wheel over a list box scrolls the parts and leaves the box as it was")
                tip = g.Hint(editor.headings[7], "x")
                tip._show()
                pump(root)
                ok(tip.tip is not None and tip.tip.winfo_exists(), "a heading shows its explanation")
                tip._leave(None)
        finally:
            state["editor"].closed = True
            root.destroy()

    def fake_mainloop(self, n=0):
        self.after(150, lambda: check(self))
        real(self, n)

    real = tk.Misc.mainloop
    made = g.Editor

    def keep(*args, **kwargs):
        state["editor"] = made(*args, **kwargs)
        return state["editor"]

    tk.Misc.mainloop, g.Editor = fake_mainloop, keep
    try:
        ok(g.main([str(folder)]) == 0, f"python -m kk2vrc.gui_parts {folder.name}: opened and closed")
    finally:
        tk.Misc.mainloop, g.Editor = real, made


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    tables()
    for name in NAMES:
        file_alone(name)
    unknown_keys()
    answers = Answers()
    for name in NAMES:
        window_hidden(name, answers)
    if "--no-shots" not in sys.argv:
        print("window, shown")
        for name in NAMES:
            window_shown(name)
        window_shown("sample_b", size=(1280, 680), tag="_1280x680")          # 1920x1080 at 150 %: Windows draws 1280x720 and enlarges it
        window_shown("sample_b", size=(1280, 680), tag="_1280x680_end", scroll=1.0)
        window_shown("sample_b", size=(1880, 1000), tag="_1880x1000")        # 1920x1080 at 100 %
    ok(g.main([]) == 2, "no folder given: the usage line, no window")
    print(f"\n{count['pass']} passed, {count['fail']} failed")
    return 1 if count["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
