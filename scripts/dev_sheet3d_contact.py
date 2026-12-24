"""Before/after contact sheet of one test character of the sheet3d work.

    python scripts/dev_sheet3d_contact.py <character> [<after feet folder, default a4>]

Row 1 "before": work/sheet3d/before/<c>/preview (kk2vrc/sheet.py as it was), row 2 "after": the full build's pictures
work/sheet3d/out/s3d_<c>/preview (front, left, back) and the feet close-ups of the same code (work/sheet3d/<a4>/<c>/preview).
Writes work/sheet3d/contact_<c>.jpg.
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent / "work" / "sheet3d"
name = sys.argv[1]
feet = sys.argv[2] if len(sys.argv) > 2 else "a4"
height = 760
rows = [
    ("before", [ROOT / "before" / name / "preview" / f"{view}.png" for view in ("front", "left", "back", "feet_left", "feet_34", "feet_back")]),
    ("after", [ROOT / "out" / f"s3d_{name}" / "preview" / f"{view}.png" for view in ("front", "left", "back")]
     + [ROOT / feet / name / "preview" / f"{view}.png" for view in ("feet_left", "feet_34", "feet_back")]),
]
made = []
for label, paths in rows:
    images = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        images.append(image.resize((max(int(image.width * height / image.height), 1), height), Image.LANCZOS))
    row = Image.new("RGB", (sum(i.width for i in images), height), (40, 40, 44))
    x = 0
    for image in images:
        row.paste(image, (x, 0))
        x += image.width
    draw = ImageDraw.Draw(row)
    draw.rectangle((0, 0, 150, 34), fill=(0, 0, 0))
    draw.text((10, 8), label.upper(), fill=(255, 255, 255))
    made.append(row)
sheet = Image.new("RGB", (max(r.width for r in made), height * len(made)), (40, 40, 44))
for k, row in enumerate(made):
    sheet.paste(row, (0, k * height))
out = ROOT / f"contact_{name}.jpg"
sheet.save(out, quality=88)
print(out, sheet.size)
