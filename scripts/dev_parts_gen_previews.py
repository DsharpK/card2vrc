r"""Joins a build's three previews into one picture: python scripts\dev_parts_gen_previews.py final_sample_c -> work\parts_pipeline\final\_previews_<name>.jpg"""
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for name in sys.argv[1:]:
    pictures = [Image.open(ROOT / "work" / "parts_pipeline" / "out" / name / "preview" / f"{view}.png").convert("RGB") for view in ("front", "left", "back")]
    pictures = [picture.resize((int(picture.width * 900 / picture.height), 900)) for picture in pictures]
    sheet = Image.new("RGB", (sum(picture.width for picture in pictures), 900))
    x = 0
    for picture in pictures:
        sheet.paste(picture, (x, 0))
        x += picture.width
    sheet.save(ROOT / "work" / "parts_pipeline" / "final" / f"_previews_{name}.jpg", quality=90)
