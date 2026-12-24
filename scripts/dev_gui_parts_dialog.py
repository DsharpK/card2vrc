"""Developer check of the "파츠 분해도 방식" part of the "그림으로 만들기…" dialog (kk2vrc\\gui.py), without a person.

    python scripts\\dev_gui_parts_dialog.py

Nothing of the pipeline is run: the window is put into its dry-run mode (state["dry_run"]), in which a button only
records the command line it would start, and those command lines are checked. The way a command is started and its
lines reach the log is checked once with a two-line python command in place of kk2vrc_sheet.py. Message boxes are
answered by the script, os.startfile is recorded instead of opening anything. The main window and the dialog are on
the screen for about two seconds; a picture of the dialog goes to work\\gui_parts_test\\dialog.png.
"""
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from kk2vrc import gui, gui_parts  # noqa: E402

SOURCE = ROOT / "work" / "parts_pipeline" / "final"
WORK = ROOT / "work" / "gui_parts_test"
count = {"pass": 0, "fail": 0}
asked, opened = [], []
answer = {"yes": True}


def ok(condition, what: str) -> bool:
    count["pass" if condition else "fail"] += 1
    print(("  ok    " if condition else "  FAIL  ") + what)
    return bool(condition)


for _name in ("askyesno", "askyesnocancel", "showerror", "showinfo"):
    setattr(gui.messagebox, _name, lambda title, text="", _name=_name, **_: asked.append((_name, text)) or (answer["yes"] if _name.startswith("ask") else None))
os.startfile = lambda path, *_: opened.append(str(path))


def test(root, state, sheet_window, messages, out_var, profile_var, log, **_):
    def pump(seconds=0.0):
        end = time.time() + seconds
        root.update()
        while time.time() < end:
            root.update()
            time.sleep(0.02)

    def pressed(button, said=None):
        """Presses a button; returns the command it recorded (None when it started nothing) and the last message box."""
        before, asked[:] = len(state["commands"]), []
        button.invoke()
        pump()
        return (state["commands"][-1] if len(state["commands"]) > before else None), (asked[-1] if asked else None)

    def run():
        try:
            checks()
        finally:
            editor = state["parts_editor"]
            if editor is not None and editor.alive():
                editor.plan.saved = editor.plan.text()      # nothing to ask about
                editor.close()
            root.destroy()

    def checks():
        state["dry_run"] = True
        new, old, out = WORK / "dialog_new", WORK / "dialog_old", WORK / "dialog_out"
        for folder in (new, old, out):
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
        shutil.copyfile(SOURCE / "sample_c" / "parts_plan.json", old / "parts_plan.json")
        picture = WORK / "dialog_picture.png"
        picture.write_bytes(b"not opened by the dialog")
        python, script, profile = gui.parts_command("illustration", "p", "f")[0], str(ROOT / "kk2vrc_sheet.py"), profile_var.get()
        ok(Path(python).name.lower() == "python.exe" and Path(script).is_file(), f"the command is python.exe -u {script}")
        tail = ["--profile", profile] if profile else []

        print("dialog")
        d = sheet_window()
        pump(0.3)
        texts = [str(w.cget("text")) for w in walk(d["top"]) if w.winfo_class() == "TButton"]
        for text in ("빈 템플릿만 만들기", "① 의상 학습", "② 시트 그리기", "③ 3D로 만들기", "① 파츠 목록 만들기", "② 파츠 목록 고치기", "③ 그리기 + 패키지 만들기",
                     "삼면도", "분해도", "파츠별 확인 그림", "출력 폴더"):
            ok(text in texts, f"button: {text}")
        frames = [str(w.cget("text")) for w in walk(d["top"]) if w.winfo_class() == "TLabelframe"]
        ok(len(frames) == 2 and "파츠 분해도 방식" in frames[1], f"two ways, each in its own frame: {frames}")
        d["top"].lift()
        d["top"].attributes("-topmost", True)
        pump(0.4)
        from PIL import ImageGrab
        screen = ImageGrab.grab()
        real = screen.width / root.winfo_screenwidth()
        x, y, wide, high = d["top"].winfo_rootx(), d["top"].winfo_rooty(), d["top"].winfo_width(), d["top"].winfo_height()
        screen.crop((round(x * real), round(y * real), round((x + wide) * real), round((y + high) * real))).save(WORK / "dialog.png")
        print(f"  shot  {WORK / 'dialog.png'}  dialog {wide}x{high} on a {root.winfo_screenwidth()}x{root.winfo_screenheight()} screen")
        ok(wide <= 1280 and high <= 680, "the dialog fits a 1920x1080 screen at 150 % (1280x720 for the window)")
        d["top"].attributes("-topmost", False)

        print("① 파츠 목록 만들기")
        plan, edit, build = d["buttons"]["plan"], d["buttons"]["edit"], d["buttons"]["build"]
        command, box = pressed(plan)
        ok(command is None and box and box[0] == "showinfo", "nothing filled in: a sentence, nothing started")
        d["picture"].set(str(picture))
        d["folder"].set(str(new))
        command, box = pressed(plan)
        ok(command == [python, "-u", script, "parts", str(picture), str(new)] + tail and box is None, f"new folder: {' '.join(command[2:]) if command else command}")
        d["folder"].set(str(old))
        answer["yes"] = False
        command, box = pressed(plan)
        ok(command is None and box and box[0] == "askyesno" and "이미 파츠 목록" in box[1], "a list is there already: asks, 아니요 starts nothing")
        answer["yes"] = True
        command, box = pressed(plan)
        ok(command == [python, "-u", script, "parts", str(picture), str(old), "--redo", "plan"] + tail, "예: the list is made anew (--redo plan, so that the run stops after it)")
        d["redo"].set("03")
        d["seed"].set("9")
        command, _ = pressed(plan)
        ok(command is not None and "03" not in command and "--seed" not in command and "--out" not in command, "① takes neither '다시 그릴 파츠' nor the seed nor an output folder")
        d["redo"].set("")
        d["seed"].set("")

        print("③ 그리기 + 패키지 만들기")
        out_var.set("")
        command, box = pressed(build)
        ok(command is None and box and "출력 폴더" in box[1], "no output folder: a sentence, nothing started")
        out_var.set(str(out))
        command, box = pressed(build)
        ok(command == [python, "-u", script, "parts", str(picture), str(old), "--out", str(out)] + tail and box is None, f"plain: {' '.join(command[3:]) if command else command}")
        d["redo"].set("3, 05 turnaround 03")
        d["seed"].set("7")
        command, _ = pressed(build)
        ok(command == [python, "-u", script, "parts", str(picture), str(old), "--out", str(out), "--redo", "03,05,turnaround", "--seed", "7"] + tail,
           "'3, 05 turnaround 03' and seed 7 -> --redo 03,05,turnaround --seed 7")
        d["seed"].set("seven")
        command, box = pressed(build)
        ok(command is None and box and "시드" in box[1], "a seed that is not a number: a sentence, nothing started")
        d["seed"].set("")
        d["redo"].set("all")
        answer["yes"] = False
        command, box = pressed(build)
        ok(command is None and box and box[0] == "askyesno" and "parts_plan.json.old" in box[1], "all: warns that the corrected list is put away; 아니요 starts nothing")
        d["redo"].set("03, sleeves")
        command, box = pressed(build)
        ok(command is None and box and "sleeves" in box[1], "a word that is neither a number nor a step: asks; 아니요 starts nothing")
        answer["yes"] = True
        command, _ = pressed(build)
        ok(command is not None and command[command.index("--redo") + 1] == "03,sleeves", "예: passed on as typed")
        d["redo"].set("")
        d["folder"].set(str(new))
        command, box = pressed(build)
        ok(command is None and box and "아직 파츠 목록이 없습니다" in box[1], "a folder without a list: told to do ① first")

        print("완성된 분해도 그림")
        d["source"].set("sheet")
        d["tick"](False)
        ok(plan.instate(["disabled"]) and edit.instate(["disabled"]) and build.instate(["!disabled"]), "①② are off, ③ is on")
        ok(str(d["picture_label"].cget("text")) == "분해도 그림", "the first box is called 분해도 그림")
        command, box = pressed(build)
        ok(command == [python, "-u", script, "parts-sheet", str(picture), str(new), "--out", str(out)] + tail and box is None, f"③: {' '.join(command[3:]) if command else command}")
        d["redo"].set("2,read")
        command, _ = pressed(build)
        ok(command is not None and command[command.index("--redo") + 1] == "02,read", "--redo 02,read")
        d["redo"].set("")
        d["source"].set("illustration")
        d["tick"](False)
        ok(plan.instate(["!disabled"]) and str(d["picture_label"].cget("text")) == "일러스트", "back to 원화 한 장: ① is on again")

        print("② 파츠 목록 고치기")
        asked[:] = []
        edit.invoke()
        pump()
        ok(state["parts_editor"] is None and asked and asked[-1][0] == "showinfo", "a folder without a list: a sentence, no window")
        d["folder"].set(str(old))
        edit.invoke()
        pump(0.3)
        editor = state["parts_editor"]
        ok(editor is not None and editor.alive() and len(editor.rows) == 12, "the editor opens with the 12 parts of the list")
        edit.invoke()
        pump()
        ok(state["parts_editor"] is editor, "pressed again: the same window, not a second one")
        editor.rows[3]["words"].insert("end", " with white cuffs")
        pump()
        command, box = pressed(build)
        ok(command is None and box and "저장하지 않은" in box[1], "③ with unsaved corrections in the editor: told to save first")
        ok(editor.save() and d["redo"].get() == "", "saved before anything was drawn: nothing to draw again")
        (old / "turnaround.png").write_bytes(b"x")
        editor.rows[5]["words"].insert("end", ", sheer")
        editor.rows[3]["words"].insert("end", " and bows")
        editor.rows[1]["side"].current(1)       # side, length and colour need no new drawing
        editor.rows[1]["side"].event_generate("<<ComboboxSelected>>")
        pump()
        ok(editor.save() and d["redo"].get() == "04,06", f"saved after a drawing: the parts with new words are put into '다시 그릴 파츠' ({d['redo'].get()})")
        command, _ = pressed(build)
        ok(command is not None and command[command.index("--redo") + 1] == "04,06", "and ③ passes them on")
        d["redo"].set("")

        print("결과 열기")
        d["tick"](False)
        states = {name: button.instate(["!disabled"]) for name, button in d["opens"].items()}
        ok(states == {"turnaround.png": True, "breakdown.png": False, "parts_overview.jpg": False, "out": True}, f"only what is there can be opened: {states}")
        for name in ("breakdown.png", "parts_overview.jpg"):
            (old / name).write_bytes(b"x")
        d["tick"](False)
        opened[:] = []
        for button in d["opens"].values():
            button.invoke()
        ok(opened == [str(old / "turnaround.png"), str(old / "breakdown.png"), str(old / "parts_overview.jpg"), str(out)], "each button opens its file; 출력 폴더 the output folder")

        print("one job at a time")
        state["parts_job"] = "③ 그리기 + 패키지 만들기"
        d["tick"](False)
        ok(all(button.instate(["disabled"]) for button in d["buttons"].values()) and "진행 중" in str(d["status"].cget("text")), "while a job runs the three buttons are off and the dialog says so")
        before = len(state["commands"])
        d["buttons"]["build"].state(["!disabled"])
        command, box = pressed(build)
        ok(command is None and len(state["commands"]) == before and box and "진행 중" in box[1], "and a press that got through starts nothing")
        old_way = next(w for w in walk(d["top"]) if w.winfo_class() == "TButton" and str(w.cget("text")) == "③ 3D로 만들기")
        asked[:] = []
        old_way.invoke()
        pump()
        ok(asked and "진행 중" in asked[-1][1], "the buttons of the other way wait as well")
        state["parts_job"] = None
        d["tick"](False)

        print("starting a command and reading its lines (a two-line python command in place of kk2vrc_sheet.py)")
        state["dry_run"] = False
        package = out / "x.unitypackage"
        package.write_bytes(b"x")
        real_command = gui.parts_command
        gui.parts_command = lambda *args, **kwargs: [python, "-u", "-c", f"print('한글 줄'); print(r'OK  package: {package}')"]
        try:
            d["redo"].set("05")
            build.invoke()
            pump()
            ok(state["parts_job"] == "③ 그리기 + 패키지 만들기", "the job is running")
            d["tick"](False)
            ok(build.instate(["disabled"]), "its button is off meanwhile")
            end = time.time() + 20
            while state["parts_job"] and time.time() < end:
                pump(0.1)
            pump(0.3)
            text = log.get("1.0", "end")
            ok(state["parts_job"] is None and "한글 줄" in text and "끝났습니다" in text, "its lines are in the log of the main window (Korean intact), then '끝났습니다'")
            ok(state["parts_package"] == str(package) and d["redo"].get() == "", "the package it named is known; '다시 그릴 파츠' is emptied after a good run")
            gui.parts_command = lambda *args, **kwargs: [python, "-u", "-c", "import sys; print('FAILED  x'); sys.exit(1)"]
            build.invoke()
            end = time.time() + 20
            pump(0.1)
            while state["parts_job"] and time.time() < end:
                pump(0.1)
            d["tick"](False)
            ok("실패했습니다" in str(d["status"].cget("text")) and build.instate(["!disabled"]), "a command that fails: the dialog says so, the buttons are back")
        finally:
            gui.parts_command = real_command
            state["dry_run"] = True

    root.after(500, run)


def walk(widget):
    yield widget
    for child in widget.winfo_children():
        yield from walk(child)


ok(gui.parts_redo(" 3,05  Turnaround 3 ") == (["03", "05", "turnaround"], []) and gui.parts_redo("") == ([], []) and gui.parts_redo("123 x")[1] == ["123", "x"],
   "parts_redo: numbers to two digits, steps in small letters, each once")
gui.run(None, _test=test)
ok(gui_parts is not None, "the window closed")
print(f"\n{count['pass']} passed, {count['fail']} failed")
sys.exit(1 if count["fail"] else 0)
