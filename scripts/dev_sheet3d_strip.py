"""Put pictures side by side: python scripts/dev_sheet3d_strip.py <out.jpg> <height> <picture> [<picture> ...]  ("|" starts a new row)"""
import sys
from PIL import Image
out, height = sys.argv[1], int(sys.argv[2])
rows, row = [], []
for name in sys.argv[3:]:
    if name == "|":
        rows.append(row); row = []
        continue
    image = Image.open(name).convert("RGB")
    row.append(image.resize((max(int(image.width * height / image.height), 1), height), Image.LANCZOS))
rows.append(row)
width = max(sum(i.width for i in r) for r in rows)
sheet = Image.new("RGB", (width, height * len(rows)), (40, 40, 44))
for k, r in enumerate(rows):
    x = 0
    for image in r:
        sheet.paste(image, (x, k * height)); x += image.width
sheet.save(out, quality=90)
print(out, sheet.size)
