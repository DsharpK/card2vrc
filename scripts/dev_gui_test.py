"""Developer check of the window: opens it, takes a picture, answers the shrink question, runs one conversion."""
import sys
import threading
from pathlib import Path
from tkinter import messagebox

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from kk2vrc import gui  # noqa: E402

card, out, shot = sys.argv[1], sys.argv[2], sys.argv[3]
asked = []
messagebox.askyesno = lambda title, text, **kw: asked.append((title, text)) or False  # the popup itself needs a person


def test(root, messages, state, begin, card_var, out_var, outfit_var, log, **_):
    card_var.set(card)
    out_var.set(out)
    outfit_var.set("1")

    def grab(name):
        root.update()
        from PIL import ImageGrab
        x, y, w, h = root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height()
        ImageGrab.grab((x, y, x + w, y + h)).save(name)

    def watch():
        if state["busy"]:
            root.after(1000, watch)
            return
        grab(shot.replace(".png", "_done.png"))
        text = log.get("1.0", "end")
        print(text)
        print("ASKED:", len(asked), asked[0][0] if asked else "")
        print("RESULT:", state["report"])
        root.destroy()

    def start():
        root.lift()
        root.attributes("-topmost", True)
        grab(shot)
        begin()
        root.after(1000, watch)

    root.after(800, start)


gui.run(None, _test=test)
