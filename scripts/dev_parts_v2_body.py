r"""parts v2: the limb map and joints of the body template (parts_gen.body_map), drawn for checking.

    python scripts\dev_parts_v2_body.py <sheet folder> [out.png]      template with limb colours, joints and the cut lines of every "length"
"""
import io
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from kk2vrc import parts_gen  # noqa: E402

COLOURS = {1: (200, 200, 200), 2: (240, 120, 120), 3: (120, 160, 240), 4: (240, 190, 90), 5: (110, 200, 140)}


def picture(folder: Path, source: str | None = None) -> Image.Image:
    started = time.time()
    found = parts_gen.body_map(folder, source=source)
    print(f"body_map ({found['source']}): {time.time() - started:.1f} s")
    template, cells = parts_gen.template3(folder)
    sheet = template.convert("RGB")
    draw = ImageDraw.Draw(sheet)
    for view, (x0, x1) in cells.items():
        labels = found["labels"][view]
        tint = np.asarray(sheet.crop((x0, 0, x1, sheet.height))).copy()
        for label, colour in COLOURS.items():
            tint[labels == label] = (0.5 * tint[labels == label] + 0.5 * np.array(colour)).astype(np.uint8)
        sheet.paste(Image.fromarray(tint), (x0, 0))
        joints = found["joints"][view]
        print(view, {name: [round(v) for v in point] for name, point in joints.items()})
        for name, (x, y) in joints.items():
            draw.ellipse((x0 + x - 3, y - 3, x0 + x + 3, y + 3), fill=(220, 0, 0))
        for limb in ("left_arm", "right_arm", "left_leg", "right_leg"):
            words = parts_gen.ARM_LENGTHS if limb.endswith("arm") else parts_gen.LEG_LENGTHS
            for word in words:
                line = parts_gen.cut_line(found, view, limb, word)
                if line is None:
                    continue
                (px, py), (dx, dy) = line
                draw.line((x0 + px - 30 * dy, py + 30 * dx, x0 + px + 30 * dy, py - 30 * dx), fill=(0, 90, 255), width=2)
    return sheet


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "work" / "parts_v2" / "_body_map.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    picture(folder, None).save(out)
    picture(folder, "template").save(out.with_name(out.stem + "_fallback.png"))
    print(out)
