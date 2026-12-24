"""A small window: drop a card, pick a folder, press the button."""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .settings import ROOT, load as load_settings

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:  # dragging is a convenience, not a requirement
    DND_FILES = TkinterDnD = None


HEELS = {"자동 (기본 평발, 굽 있는 신발이면 감지)": None, "평발로 고정": "flat", "낮은 굽으로 고정": "low", "하이힐로 고정": "high",
         "아바타 발 건드리지 않음": "keep"}
PARTS_STEPS = ("plan", "turnaround", "parts", "settle", "tidy", "read", "all")     # what kk2vrc_sheet.py parts --redo takes beside part numbers


def parts_redo(text: str) -> tuple[list[str], list[str]]:
    """'다시 그릴 파츠' as typed ("3, 05 turnaround") -> (the --redo words, those of them that are neither a part number nor a known step)."""
    words, odd = [], []
    for word in text.replace(",", " ").lower().split():
        if word.isdigit() and len(word) <= 2:
            word = word.zfill(2)
        elif word not in PARTS_STEPS:
            odd.append(word)
        if word not in words:
            words.append(word)
    return words, odd


def parts_command(source: str, picture, folder, out: str = "", redo=(), seed: str = "", profile: str = "") -> list[str]:
    """The command line of one run of the parts way: kk2vrc_sheet.py parts (`source` "illustration") or parts-sheet ("sheet").
    Without `out` an illustration gets its list of parts and the run stops there (when the list is new)."""
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe" and python.with_name("python.exe").is_file():
        python = python.with_name("python.exe")     # the one that writes its lines to us
    command = [str(python), "-u", str(ROOT / "kk2vrc_sheet.py"), "parts-sheet" if source == "sheet" else "parts", str(picture), str(folder)]
    if out:
        command += ["--out", str(out)]
    if redo:
        command += ["--redo", ",".join(redo)]
    if str(seed).strip():
        command += ["--seed", str(seed).strip()]
    if profile:
        command += ["--profile", profile]
    return command


def run(card: str | None = None, _test=None) -> int:
    settings = load_settings()
    root = TkinterDnD.Tk() if TkinterDnD else tk.Tk()
    root.title("kk2vrc — 코이카츠 카드 → VRChat 의상 패키지")
    root.geometry("760x560")
    messages: queue.Queue = queue.Queue()
    state = {"busy": False, "folder": None, "report": None,
             # the parts way (sheet_window): the step that is running, its last line, how it ended, the package it named
             "parts_job": None, "parts_last": "", "parts_result": "", "parts_package": None, "parts_editor": None,
             "dry_run": bool(os.environ.get("KK2VRC_DRY_RUN")), "commands": []}     # dry run: commands are logged and kept, not run

    card_var = tk.StringVar(value=card or "")
    out_var = tk.StringVar(value=settings.get("default_output", str(ROOT / "output")))
    outfit_var = tk.StringVar(value="")
    profiles = sorted(p.name for p in (ROOT / "profiles").iterdir() if (p / "config.json").exists())
    profile_var = tk.StringVar(value=settings.get("default_profile", profiles[0] if profiles else ""))
    force_var = tk.BooleanVar(value=False)
    heel_var = tk.StringVar(value=next(iter(HEELS)))

    frame = ttk.Frame(root, padding=12)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(1, weight=1)

    ttk.Label(frame, text="카드 PNG").grid(row=0, column=0, sticky="w")
    card_entry = ttk.Entry(frame, textvariable=card_var)
    card_entry.grid(row=0, column=1, sticky="ew", padx=6)
    ttk.Button(frame, text="찾기", command=lambda: card_var.set(
        filedialog.askopenfilename(filetypes=[("Koikatsu card", "*.png")]) or card_var.get())).grid(row=0, column=2)
    ttk.Label(frame, text="(카드 파일을 이 창에 끌어다 놓아도 됩니다)", foreground="#666").grid(row=1, column=1, sticky="w", padx=6)

    ttk.Label(frame, text="출력 폴더").grid(row=2, column=0, sticky="w", pady=(8, 0))
    ttk.Entry(frame, textvariable=out_var).grid(row=2, column=1, sticky="ew", padx=6, pady=(8, 0))
    ttk.Button(frame, text="찾기", command=lambda: out_var.set(
        filedialog.askdirectory() or out_var.get())).grid(row=2, column=2, pady=(8, 0))

    options = ttk.Frame(frame)
    options.grid(row=3, column=0, columnspan=3, sticky="w", pady=8)
    ttk.Label(options, text="아바타").pack(side="left")
    ttk.Combobox(options, textvariable=profile_var, values=profiles, width=18, state="readonly").pack(side="left", padx=(4, 16))
    ttk.Label(options, text="코디 번호 (비우면 전부, 예: 0,2)").pack(side="left")
    ttk.Entry(options, textvariable=outfit_var, width=10).pack(side="left", padx=(4, 16))
    ttk.Checkbutton(options, text="게임에서 다시 내보내기", variable=force_var).pack(side="left")

    feet = ttk.Frame(frame)
    feet.grid(row=4, column=0, columnspan=3, sticky="w", pady=(0, 8))
    ttk.Label(feet, text="신발 밑 발 모양").pack(side="left")
    ttk.Combobox(feet, textvariable=heel_var, values=list(HEELS), width=40, state="readonly").pack(side="left", padx=(4, 0))

    buttons = ttk.Frame(frame)
    buttons.grid(row=5, column=0, columnspan=3, sticky="w")
    start = ttk.Button(buttons, text="변환 시작")
    start.pack(side="left")
    open_folder = ttk.Button(buttons, text="결과 폴더 열기", state="disabled", command=lambda: os.startfile(state["folder"]))
    open_folder.pack(side="left", padx=6)
    open_report = ttk.Button(buttons, text="리포트 열기", state="disabled", command=lambda: os.startfile(state["report"]))
    open_report.pack(side="left")
    ttk.Button(buttons, text="그림으로 만들기…", command=lambda: sheet_window()).pack(side="left", padx=(24, 0))

    def sheet_window():
        """An outfit from drawings: draft the layers from an illustration, then build the package from them."""
        top = tk.Toplevel(root)
        top.title("kk2vrc — 그림으로 의상 만들기 (삼면도 시트 / 파츠 분해도)")
        box = ttk.Frame(top, padding=12)
        box.pack(fill="both", expand=True)
        picture_var, folder_var, style_var = tk.StringVar(), tk.StringVar(), tk.StringVar()
        picture_label = ttk.Label(box, text="일러스트")
        picture_label.grid(row=0, column=0, sticky="w")
        ttk.Entry(box, textvariable=picture_var, width=70).grid(row=0, column=1, padx=6, pady=3)
        ttk.Button(box, text="찾기", command=lambda: picture_var.set(
            filedialog.askopenfilename(parent=top, filetypes=[("그림", "*.png *.jpg *.jpeg *.webp")]) or picture_var.get())).grid(row=0, column=2)
        ttk.Label(box, text="시트 폴더").grid(row=1, column=0, sticky="w")
        ttk.Entry(box, textvariable=folder_var, width=70).grid(row=1, column=1, padx=6, pady=3)
        ttk.Button(box, text="찾기", command=lambda: folder_var.set(filedialog.askdirectory(parent=top) or folder_var.get())).grid(row=1, column=2)
        ttk.Label(box, text="의상 이름").grid(row=2, column=0, sticky="w")
        ttk.Entry(box, textvariable=style_var, width=24).grid(row=2, column=1, sticky="w", padx=6, pady=3)
        old = ttk.LabelFrame(box, text="삼면도 시트 방식 (의상 학습 → 시트 → 3D)", padding=8)
        old.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        ttk.Label(old, justify="left", text=(
            "① 의상 학습: 일러스트의 디자인을 이 PC의 생성기에 가르칩니다(약 15분, 의상마다 한 번. ComfyUI는 꺼 두세요).\n"
            "    건너뛰면 태그만으로 그려서 '비슷한 종류의 다른 옷'이 나옵니다.\n"
            "② 시트 그리기: ComfyUI가 켜져 있어야 합니다. 소체에 맞춘 삼면도(앞·옆·뒤)를 레이어별로 시트 폴더에 만듭니다(약 8분).\n"
            "    sheet_*.png 가 완성된 그림, overview.png 가 잘라낸 레이어입니다. 레이어 PNG는 그림 도구로 고쳐도 됩니다.\n"
            "③ 3D로 만들기: 시트 → .unitypackage (약 2분, AI 불필요). 출력 폴더는 본 창의 '출력 폴더'를 씁니다.")).pack(anchor="w")
        row = ttk.Frame(old)
        row.pack(anchor="w", pady=(8, 0))

        def launch(job):
            def task():
                try:
                    from . import sheet as sheets
                    from .pipeline import ROOT, load_settings
                    from .profile import Profile
                    emit = lambda line: messages.put(("log", line))  # noqa: E731
                    settings = load_settings()
                    profile = Profile(ROOT / "profiles" / (profile_var.get() or settings["default_profile"]))
                    if job == "template":
                        sheets.templates(profile, folder_var.get().strip(), log=emit)
                    elif job == "learn":
                        from . import sheet_learn
                        sheet_learn.learn(picture_var.get().strip(), style_var.get().strip(), settings, log=emit)
                    elif job == "draw":
                        from . import sheet_gen, sheet_learn
                        style = style_var.get().strip()
                        learnt = Path(settings.get("sheet_generator", {}).get("comfy_dir", "")) / "models" / "loras" / sheet_learn.lora_file(style)
                        if style and not learnt.exists():
                            emit(f"'{style}' 은(는) 아직 학습되지 않았습니다. 태그만으로 그립니다.")
                            style = ""
                        sheet_gen.generate(picture_var.get().strip(), folder_var.get().strip(), settings, profile, style=style, log=emit)
                        os.startfile(os.path.join(folder_var.get().strip(), "overview.png"))
                    else:
                        result = sheets.convert(folder_var.get().strip(), out_var.get().strip(), log=emit)
                        os.startfile(result["folder"])
                except Exception as error:  # noqa: BLE001 - shown to the user
                    messages.put(("log", f"실패: {error}"))
            if state["parts_job"]:
                messagebox.showinfo("kk2vrc", f"'{state['parts_job']}' 이(가) 진행 중입니다. 끝난 뒤에 다시 누르세요.", parent=top)
                return
            if job == "learn":
                if not picture_var.get().strip() or not style_var.get().strip().isalnum():
                    messagebox.showinfo("kk2vrc", "일러스트와 의상 이름(영문·숫자, 예: sample_a)을 먼저 지정하세요.", parent=top)
                    return
            elif not folder_var.get().strip() or (job == "draw" and not picture_var.get().strip()) or (job == "build" and not out_var.get().strip()):
                messagebox.showinfo("kk2vrc", "일러스트·시트 폴더(만들 때는 본 창의 출력 폴더도)를 먼저 지정하세요.", parent=top)
                return
            threading.Thread(target=task, daemon=True).start()

        ttk.Button(row, text="빈 템플릿만 만들기", command=lambda: launch("template")).pack(side="left")
        ttk.Button(row, text="① 의상 학습", command=lambda: launch("learn")).pack(side="left", padx=(6, 0))
        ttk.Button(row, text="② 시트 그리기", command=lambda: launch("draw")).pack(side="left", padx=6)
        ttk.Button(row, text="③ 3D로 만들기", command=lambda: launch("build")).pack(side="left")

        # The second way: the outfit taken apart into parts (kk2vrc_sheet.py parts / parts-sheet, see parts_gen.py).
        new = ttk.LabelFrame(box, text="파츠 분해도 방식 (파츠 목록 → 삼면도 → 파츠별 삼면 → 분해도 → 3D)", padding=8)
        new.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        source_var, redo_var, seed_var = tk.StringVar(value="illustration"), tk.StringVar(), tk.StringVar()
        line = ttk.Frame(new)
        line.pack(anchor="w")
        ttk.Label(line, text="입력").pack(side="left")
        ttk.Radiobutton(line, text="원화 한 장", value="illustration", variable=source_var, command=lambda: tick(False)).pack(side="left", padx=(8, 0))
        ttk.Radiobutton(line, text="완성된 분해도 그림", value="sheet", variable=source_var, command=lambda: tick(False)).pack(side="left", padx=(8, 0))
        ttk.Label(line, text="(맨 위 칸에 그 그림을, '시트 폴더'에 작업 폴더를 지정)", foreground="#666").pack(side="left", padx=(8, 0))
        ttk.Label(new, justify="left", text=(
            "① 파츠 목록 만들기: 원화에서 파츠 목록(parts_plan.json)만 만들고 멈춥니다. ComfyUI가 꺼져 있으면 스스로 켜고 끝나면 끕니다.\n"
            "② 파츠 목록 고치기: 목록을 원화와 견주어 고칩니다. 품질은 거의 여기서 정해집니다(흰 커프스, 반장갑, 한쪽 다리만 …).\n"
            "③ 그리기 + 패키지 만들기: 삼면도 → 파츠별 삼면 → 분해도 → .unitypackage (의상당 10~20분). 출력 폴더는 본 창의 '출력 폴더',\n"
            "    진행 기록은 본 창에 나옵니다. 완성된 분해도 그림에서 시작할 때는 ①②가 없고 ③만 누릅니다.")).pack(anchor="w", pady=(6, 0))
        steps = ttk.Frame(new)
        steps.pack(anchor="w", pady=(8, 0))
        again = ttk.Frame(new)
        again.pack(anchor="w", pady=(8, 0))
        ttk.Label(again, text="다시 그릴 파츠").pack(side="left")
        ttk.Entry(again, textvariable=redo_var, width=26).pack(side="left", padx=(6, 16))
        ttk.Label(again, text="시드").pack(side="left")
        ttk.Entry(again, textvariable=seed_var, width=6).pack(side="left", padx=(6, 0))
        ttk.Label(new, justify="left", foreground="#666", text=(
            "비워 두면 이미 그린 것은 그대로 쓰고 빠진 것만 그립니다. 파츠 번호(03,05) = 그 파츠만 다시 / turnaround = 삼면도부터 전부 다시 /\n"
            "parts = 파츠 전부 다시 / all = 파츠 목록부터 새로(고친 목록은 치워집니다). ②에서 영어 설명을 고쳐 저장하면 그 번호가 여기에 들어옵니다.\n"
            "시드: 다시 그려도 같은 그림이 나오면 숫자를 바꿔 보세요 (비우면 1).")).pack(anchor="w", pady=(4, 0))
        results = ttk.Frame(new)
        results.pack(anchor="w", pady=(8, 0))
        ttk.Label(results, text="결과 열기").pack(side="left")
        status = ttk.Label(new, text="", foreground="#1d4ed8")
        status.pack(anchor="w", pady=(6, 0))

        def sheet_folder():
            text = folder_var.get().strip().strip('"')
            return Path(text) if text else None

        def out_folder():
            package = state["parts_package"]
            if package and Path(package).is_file():
                return Path(package).parent
            text = out_var.get().strip().strip('"')
            return Path(text) if text and Path(text).is_dir() else None

        def open_result(name):
            path = out_folder() if name == "out" else sheet_folder() / name if sheet_folder() else None
            if path is not None and path.exists():
                os.startfile(path)

        def parts_edit():
            if state["parts_job"]:
                messagebox.showinfo("kk2vrc", "그리는 중에는 파츠 목록을 고칠 수 없습니다. 끝난 뒤에 여세요.", parent=top)
                return
            if sheet_folder() is None:
                messagebox.showinfo("kk2vrc", "시트 폴더를 먼저 지정하세요.", parent=top)
                return
            from . import gui_parts
            editor, folder = state["parts_editor"], sheet_folder()
            if editor is not None and editor.alive() and editor.plan.folder == folder:
                editor.window.lift()
                editor.window.focus_force()
                return

            def saved(words):       # parts whose words were changed are only drawn again when asked for
                if words and top.winfo_exists() and (folder / "turnaround.png").is_file():
                    have = parts_redo(redo_var.get())[0]
                    redo_var.set(",".join(have + [word for word in words if word not in have]))
            # a window of the main window, not of this dialog: closing the dialog must not take unsaved corrections with it
            state["parts_editor"] = gui_parts.open_editor(root, folder, on_saved=saved)

        def parts_step(step):
            """① ("plan": the list only) or ③ ("build": everything, into the output folder)."""
            source = source_var.get()
            picture, folder, out = picture_var.get().strip().strip('"'), sheet_folder(), out_var.get().strip().strip('"')
            if state["parts_job"] or state["busy"]:
                messagebox.showinfo("kk2vrc", "다른 작업이 진행 중입니다. 끝난 뒤에 다시 누르세요.", parent=top)
                return
            if not Path(picture).is_file() or folder is None or (step == "build" and not out):
                messagebox.showinfo("kk2vrc", ("분해도 그림" if source == "sheet" else "일러스트") + " 파일과 시트 폴더"
                                    + ("(그리고 본 창의 출력 폴더)" if step == "build" else "") + "를 먼저 지정하세요.", parent=top)
                return
            redo, plan = [], folder / "parts_plan.json"
            if step == "plan":
                if plan.is_file():      # with a list in the folder the command would not stop: it would go on to draw
                    if not messagebox.askyesno("kk2vrc", "이 폴더에는 이미 파츠 목록이 있습니다. 버리고 새로 만들까요?\n"
                                               "(지금 목록은 parts_plan.json.old 로 남습니다. 고치기만 하려면 '아니요'를 누르고 ②를 누르세요.)",
                                               default="no", parent=top):
                        return
                    redo = ["plan"]
                out = ""
            else:
                if source == "illustration" and not plan.is_file():
                    messagebox.showinfo("kk2vrc", "아직 파츠 목록이 없습니다. ①로 만들고 ②에서 고친 뒤에 누르세요.", parent=top)
                    return
                editor = state["parts_editor"]
                if editor is not None and editor.alive() and editor.plan.dirty():
                    messagebox.showinfo("kk2vrc", "파츠 목록 창에 저장하지 않은 변경이 있습니다. 먼저 저장하세요.", parent=top)
                    editor.window.lift()
                    return
                redo, odd = parts_redo(redo_var.get())
                if odd and not messagebox.askyesno("kk2vrc", f"'다시 그릴 파츠'에 모르는 말이 있습니다: {', '.join(odd)}\n"
                                                   "(파츠 번호나 turnaround / parts / settle / tidy / all 을 씁니다.) 그대로 실행할까요?", default="no", parent=top):
                    return
                if source == "illustration" and {"all", "plan"} & set(redo) and not messagebox.askyesno(
                        "kk2vrc", "all / plan 은 고친 파츠 목록을 치우고(parts_plan.json.old) 새 목록을 만든 뒤 멈춥니다. 계속할까요?", default="no", parent=top):
                    return
                if seed_var.get().strip() and not seed_var.get().strip().isdigit():
                    messagebox.showinfo("kk2vrc", "시드는 숫자로 적어 주세요.", parent=top)
                    return
            command = parts_command(source, picture, folder, out, redo, seed_var.get() if step == "build" else "", profile_var.get())
            if step == "plan":
                parts_start(command, "① 파츠 목록 만들기", after=lambda: top.winfo_exists() and plan.is_file() and parts_edit())
            else:
                parts_start(command, "③ 그리기 + 패키지 만들기", after=lambda: redo_var.set(""))

        buttons = {"plan": ttk.Button(steps, text="① 파츠 목록 만들기", command=lambda: parts_step("plan")),
                   "edit": ttk.Button(steps, text="② 파츠 목록 고치기", command=parts_edit),
                   "build": ttk.Button(steps, text="③ 그리기 + 패키지 만들기", command=lambda: parts_step("build"))}
        for button in buttons.values():
            button.pack(side="left", padx=(0, 6))
        opens = {name: ttk.Button(results, text=text, command=lambda name=name: open_result(name))
                 for name, text in (("turnaround.png", "삼면도"), ("breakdown.png", "분해도"), ("parts_overview.jpg", "파츠별 확인 그림"), ("out", "출력 폴더"))}
        for button in opens.values():
            button.pack(side="left", padx=(6, 0))

        def tick(again=True):
            """Keeps the buttons to what can be done now: one job at a time, results only once they are there."""
            if not top.winfo_exists():
                return
            busy, sheet, folder = bool(state["parts_job"]) or state["busy"], source_var.get() == "sheet", sheet_folder()
            picture_label.configure(text="분해도 그림" if sheet else "일러스트")
            for name, button in buttons.items():
                button.state(["disabled" if busy or (sheet and name != "build") else "!disabled"])
            for name, button in opens.items():
                there = out_folder() is not None if name == "out" else folder is not None and (folder / name).is_file()
                button.state(["!disabled" if there else "disabled"])
            status.configure(text=f"진행 중: {state['parts_job']} — {state['parts_last'][:90]}" if state["parts_job"] else state["parts_result"])
            if again:
                root.after(700, tick)

        tick()
        return {"top": top, "picture": picture_var, "folder": folder_var, "source": source_var, "redo": redo_var, "seed": seed_var,
                "buttons": buttons, "opens": opens, "status": status, "picture_label": picture_label, "tick": tick}

    def parts_start(command, label, after=None):
        """Runs one step of the parts way as a process of its own, its lines into the log. `after`: called when it ended well."""
        state["commands"].append(command)
        if state["dry_run"]:
            write("실행하지 않음(시험): " + subprocess.list2cmdline(command))
            return
        state.update(parts_job=label, parts_last="", parts_result="")
        write(f"시작: {label}")
        write("  " + subprocess.list2cmdline(command))

        def finish(code):
            state["parts_job"] = None
            state["parts_result"] = f"{label}: " + ("끝났습니다." if code == 0 else "실패했습니다. 본 창의 기록을 확인하세요.")
            write(state["parts_result"])
            if code == 0 and after:
                after()

        def task():
            code = -1
            try:
                process = subprocess.Popen(command, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                           encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                           env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
                for line in process.stdout:
                    line = line.rstrip()
                    if line.startswith("OK  package:"):
                        state["parts_package"] = line.split(":", 1)[1].strip()
                    if line:
                        state["parts_last"] = line
                    messages.put(("log", line))
                code = process.wait()
            except OSError as error:
                messages.put(("log", f"실패: {error}"))
            messages.put(("call", lambda: finish(code)))
        threading.Thread(target=task, daemon=True).start()

    log = tk.Text(frame, height=20, wrap="word", state="disabled")
    log.grid(row=6, column=0, columnspan=3, sticky="nsew", pady=(10, 0))
    frame.rowconfigure(6, weight=1)

    def write(text: str):
        log.configure(state="normal")
        log.insert("end", text + "\n")
        log.see("end")
        log.configure(state="disabled")

    def ask_shrink(proposals) -> bool:
        # Called on the worker thread: the window's own thread shows the question and hands the answer back.
        answer = {"done": threading.Event(), "value": False}
        messages.put(("ask", (proposals, answer)))
        answer["done"].wait()
        return answer["value"]

    def work(card_path, out, outfits, profile, force, heel):
        try:
            from . import pipeline
            result = pipeline.convert(card_path, out, profile_name=profile, outfits=outfits, force_export=force,
                                      ask_shrink=ask_shrink, heel_state=heel, log=lambda line: messages.put(("log", line)))
            messages.put(("done", result))
        except Exception as error:  # noqa: BLE001 - shown to the user
            messages.put(("error", str(error)))

    def begin():
        if state["busy"]:
            return
        if state["parts_job"]:
            write(f"'{state['parts_job']}' 이(가) 진행 중입니다. 끝난 뒤에 시작하세요.")
            return
        card_path = card_var.get().strip().strip('"')
        if not Path(card_path).is_file():
            write("카드 파일을 찾을 수 없습니다: " + card_path)
            return
        try:
            outfits = [int(x) for x in outfit_var.get().replace(" ", "").split(",") if x] or None
        except ValueError:
            write("코디 번호는 0,2 처럼 숫자와 쉼표로 적어 주세요.")
            return
        state["busy"] = True
        start.configure(state="disabled")
        write(f"시작: {card_path}")
        threading.Thread(target=work, args=(card_path, out_var.get().strip(), outfits, profile_var.get(), force_var.get(),
                                            HEELS.get(heel_var.get())), daemon=True).start()

    def poll():
        try:
            while True:
                kind, payload = messages.get_nowait()
                if kind == "log":
                    write(payload)
                elif kind == "call":        # something a worker wants done on the window's own thread
                    payload()
                elif kind == "ask":
                    from . import cover
                    proposals, answer = payload
                    text = cover.question(proposals)
                    write(text)
                    answer["value"] = messagebox.askyesno("kk2vrc — 최후의 수단: 소체 Shrink 키", text, default="no", parent=root)
                    write("→ Shrink 키: " + ("사용" if answer["value"] else "사용 안 함"))
                    answer["done"].set()
                else:
                    state["busy"] = False
                    start.configure(state="normal")
                    if kind == "done":
                        state["folder"], state["report"] = str(payload["folder"]), str(payload["report"])
                        open_folder.configure(state="normal")
                        open_report.configure(state="normal")
                        write(f"완료: {payload['package']}")
                        for warning in payload["warnings"]:
                            write("경고: " + warning)
                        swayed = payload.get("sway") or {}
                        left = {(f["prefab"], f["chain"]) for f in swayed.get("findings", []) if f["kind"] != "inert"}
                        if swayed.get("error"):
                            write(("흔들림 검사가 중간에 멈췄습니다" if "result" in swayed else "흔들림 검사를 실행하지 못했습니다")
                                  + ". 머리카락·치마의 움직임은 확인이 끝나지 않았습니다(리포트의 '흔들림 검사' 참고).")
                        elif swayed:
                            fixed = sum(1 for items in (swayed.get("mended") or {}).values() for item in items if not item.get("unresolved") and not item.get("partly"))
                            write(f"흔들림 검사: 자동으로 고친 줄 {fixed}개, 아직 걸리는 줄 {len(left)}개" + (" (리포트의 '흔들림 검사' 참고)" if left else ""))
                    else:
                        write("실패: " + payload)
        except queue.Empty:
            pass
        root.after(200, poll)

    def closing():
        editor = state["parts_editor"]
        if editor is not None and editor.alive() and editor.plan.dirty():
            editor.close()      # asks whether to save
            if editor.alive():
                return
        if state["parts_job"] and not messagebox.askyesno(
                "kk2vrc", f"'{state['parts_job']}' 이(가) 진행 중입니다. 창을 닫으면 그 작업도 중간에 멈춥니다. 닫을까요?", default="no", parent=root):
            return
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", closing)
    start.configure(command=begin)
    if TkinterDnD:
        def dropped(event):
            files = root.tk.splitlist(event.data)
            if files:
                card_var.set(files[0])
        root.drop_target_register(DND_FILES)
        root.dnd_bind("<<Drop>>", dropped)
    poll()
    if _test:
        _test(root=root, messages=messages, state=state, begin=begin, card_var=card_var, out_var=out_var,
              outfit_var=outfit_var, log=log, sheet_window=sheet_window, profile_var=profile_var)
    root.mainloop()
    return 0
