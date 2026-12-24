"""Developer check of the sheet path: paints test layers over the templates from what the body's parts are,
then builds them. python -I scripts/dev_sheet_test.py <sheet folder> [height]"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from kk2vrc import raster, sheet  # noqa: E402
from kk2vrc.fit import SEGMENTS, Fitter  # noqa: E402
from kk2vrc.profile import Profile  # noqa: E402

folder = Path(sys.argv[1])
height = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
profile = Profile(ROOT / "profiles" / "sample_avatar")
sheet.templates(profile, folder, height, arms_down=0.0)
fitter = Fitter.avatar_only(profile, log=lambda text: None)
body = sheet.Body(fitter)
segment = np.array([name.replace("left_", "").replace("right_", "") for name in SEGMENTS])[fitter.av_vertex_segment]


def paint(name, wanted, colour, low=-1.0, high=9.0):
    (folder / name).mkdir(exist_ok=True)
    for view in sheet.VIEW_NAMES:
        window = raster.window_for(view, height)
        seen = body.seen(view, window)
        hit = seen.triangle >= 0
        corners = fitter.av_triangles[np.maximum(seen.triangle, 0)]
        point = (fitter.av_vertices[corners] * seen.bary[..., None]).sum(axis=2)
        part = segment[corners[..., 0]]
        on = hit & np.isin(part, wanted) & (point[..., 1] >= low) & (point[..., 1] <= high)
        image = np.zeros((window.height, window.width, 4), dtype=np.uint8)
        # A pattern that shows where each picture lands: rings every 4 cm and a grid across.
        ring = (np.floor(point[..., 1] / 0.04) % 2 == 0)
        across, _, towards, _ = raster.VIEWS[view]
        grid = (np.floor(point[..., across] / 0.02) % 2 == 0)
        shade = np.where(ring, 1.0, 0.72) * np.where(grid, 1.0, 0.9)
        tint = {"front": (1.0, 1.0, 1.0), "back": (0.8, 0.9, 1.0), "left": (1.0, 0.85, 0.85), "right": (0.85, 1.0, 0.85)}[view]
        image[..., :3] = (np.array(colour) * shade[..., None] * tint).clip(0, 255).astype(np.uint8)
        image[..., 3] = on * 255
        Image.fromarray(image).save(folder / name / f"{view}.png")


def dress(name, colour):
    """A top on the trunk and a flared skirt drawn beyond the body's outline, with a pointed hem."""
    (folder / name).mkdir(exist_ok=True)
    for view in sheet.VIEW_NAMES:
        window = raster.window_for(view, height)
        seen = body.seen(view, window)
        corners = fitter.av_triangles[np.maximum(seen.triangle, 0)]
        point = (fitter.av_vertices[corners] * seen.bary[..., None]).sum(axis=2)
        part = segment[corners[..., 0]]
        on = (seen.triangle >= 0) & (part == "torso") & (point[..., 1] >= 0.66) & (point[..., 1] <= 0.90)
        rows, columns = np.mgrid[0:window.height, 0:window.width]
        y = window.top - (rows + 0.5) / window.scale
        across = (columns + 0.5 - window.width / 2) / window.scale
        wide = (0.18 if view in ("front", "back") else 0.14) + (0.70 - y) * 0.36
        hem = 0.40 + 0.03 * np.abs(np.sin(across * 40))
        on |= (y <= 0.70) & (y >= hem) & (np.abs(across + (0.0 if view in ("front", "back") else 0.01)) <= wide)
        image = np.zeros((window.height, window.width, 4), dtype=np.uint8)
        stripes = np.where(np.floor(across / 0.03) % 2 == 0, 1.0, 0.8) * np.where(np.floor(y / 0.05) % 2 == 0, 1.0, 0.85)
        tint = {"front": (1.0, 1.0, 1.0), "back": (0.8, 0.9, 1.0), "left": (1.0, 0.85, 0.85), "right": (0.85, 1.0, 0.85)}[view]
        image[..., :3] = (np.array(colour) * stripes[..., None] * tint).clip(0, 255).astype(np.uint8)
        image[..., 3] = on * 255
        Image.fromarray(image).save(folder / name / f"{view}.png")


paint("01_leotard", ["torso"], (60, 90, 200), low=0.0, high=0.93)
dress("04_dress", (210, 70, 110))
paint("02_stockings", ["upper_leg", "lower_leg", "foot", "toes"], (40, 40, 50), high=0.52)
paint("03_gloves", ["lower_arm", "hand"] + [s for s in set(segment) if "proximal" in s or "intermediate" in s or "distal" in s], (230, 230, 240))
(folder / "sheet.json").write_text(json.dumps({
    "name": "SheetTest", "profile": "sample_avatar",
    "layers": [{"folder": "01_leotard", "label": "레오타드"}, {"folder": "02_stockings", "label": "스타킹"}, {"folder": "03_gloves", "label": "장갑"},
               {"folder": "04_dress", "label": "원피스"}],
}, ensure_ascii=False, indent=2), encoding="utf-8")
print("painted", sorted(set(segment)))
