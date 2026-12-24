"""Test copies only: give the footwear layers of a sheet folder the side picture the generator drew but did not hand on
(parts/<layer>/layer_left.png, half size) as <layer>/left.png and, mirrored, right.png.

    python scripts/dev_sheet3d_sidepics.py <sheet folder> [<sheet folder> ...]
"""
import json
import sys
from pathlib import Path

from PIL import Image

for name in sys.argv[1:]:
    folder = Path(name)
    info = json.loads((folder / "sheet.json").read_text(encoding="utf-8"))
    size = Image.open(folder / "template" / "body_left.png").size
    for entry in info["layers"]:
        source = folder / "parts" / entry["folder"] / "layer_left.png"
        if entry.get("kind") != "footwear" or not source.is_file():
            continue
        side = Image.open(source).convert("RGBA").resize(size, Image.LANCZOS)
        side.save(folder / entry["folder"] / "left.png")
        side.transpose(Image.FLIP_LEFT_RIGHT).save(folder / entry["folder"] / "right.png")
        print(folder.name, entry["folder"], "left.png + right.png", size)
