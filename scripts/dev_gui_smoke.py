"""Opens the window and its sheet dialog without a person: builds every widget, lists the buttons, closes."""
import sys
import tkinter as tk
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
from kk2vrc import gui  # noqa: E402


def walk(widget):
    yield widget
    for child in widget.winfo_children():
        yield from walk(child)


def check(root):
    def texts(top):
        return [w.cget("text") for w in walk(top) if w.winfo_class() in ("TButton", "Button")]
    print("main buttons:", texts(root))
    for widget in walk(root):
        if widget.winfo_class() == "TButton" and "그림으로" in str(widget.cget("text")):
            widget.invoke()
    root.update()
    tops = [w for w in walk(root) if isinstance(w, tk.Toplevel)]
    print("dialogs:", [(t.title(), texts(t)) for t in tops])
    root.after(200, root.destroy)


def fake_mainloop(self, n=0):
    self.after(300, lambda: check(self))
    real(self, n)


real = tk.Misc.mainloop
tk.Misc.mainloop = fake_mainloop
gui.main() if hasattr(gui, "main") else gui.run()
print("closed without errors")
