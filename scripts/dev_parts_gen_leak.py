r"""Prototype of the cross-check between part layers: what in one part's picture is another part (a leak)?
    python scripts\dev_parts_gen_leak.py sample_c
"""
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from PIL import Image  # noqa: E402

from kk2vrc import parts, parts_gen  # noqa: E402

folder = ROOT / "work" / "parts_pipeline" / sys.argv[1]
data = parts.load(folder)
layers = {part["id"]: {view: Image.open(folder / "parts" / part["folder"] / f"layer_{view}.png").convert("RGBA") for view in parts_gen.VIEWS}
          for part in data["parts"] if part.get("on_body")}
found = parts_gen.leaks(layers)
for part, views in found.items():
    for view, items in views.items():
        for item in items:
            print(part, view, "<-", item["owner"], f"share {item['share']:.2f}", item["why"])
