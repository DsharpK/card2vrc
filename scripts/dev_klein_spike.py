"""Helpers for trying FLUX.2 klein (kk2vrc\\klein.py) by hand: inputs, a job runner that keeps every picture with
its instruction, contact sheets, and the registration measurement against the body template.

    python scripts\\dev_klein_spike.py inputs            cut the reference pictures into work\\klein_spike\\inputs
    python scripts\\dev_klein_spike.py run <jobs.json>   run a list of jobs (see run_jobs) one after another

A job: {"out": "e1_part_front/sample_c_jacket_s1.png", "text": "...", "refs": ["inputs/sample_c_char.png", ...],
        "size": [1024, 1024], "seed": 1, optional "steps", "cfg", "negative", "ref_mp": megapixels a reference is
        shrunk to (0 = as it is)}. Paths are relative to work\\klein_spike. A job whose picture exists is skipped.
Every picture gets a line in work\\klein_spike\\log.jsonl (instruction, references, seed, seconds).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kk2vrc import klein  # noqa: E402

SPIKE = ROOT / "work" / "klein_spike"
SHEET = ROOT / "work" / "sheet_sample_a_f"


def vram() -> int:
    """MiB of video memory in use (all programs)."""
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0])
    except Exception:
        return -1


def inputs() -> None:
    folder = SPIKE / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    new = Image.open("<REF_IMAGES>/reference_breakdown.jpg").convert("RGB")
    character = new.crop((0, 0, 435, 800))
    character.resize((736, 1360), Image.LANCZOS).save(folder / "sample_c_char.png")
    sample_a = Image.open("<REF_IMAGES>/reference_a.png").convert("RGBA")
    box = sample_a.getchannel("A").point(lambda value: 255 if value > 8 else 0).getbbox()      # the figure, without the empty room around
    sample_a = sample_a.crop((max(box[0] - 24, 0), max(box[1] - 24, 0), min(box[2] + 24, sample_a.width), min(box[3] + 24, sample_a.height)))
    klein.fit_reference(sample_a).save(folder / "sample_a.png")
    klein.fit_reference(Image.open(ROOT / "refs" / "sample_b_ninja.png")).save(folder / "sample_b.png")
    new.crop((435, 0, 1855, 800)).save(folder / "sample_c_target_sheet.png")
    # Parts cut by hand from the hand-made breakdown (the right side of reference_breakdown.jpg): the ground truth.
    crops = {"jacket_front": (462, 108, 745, 362), "jacket_back": (748, 108, 1003, 362), "jacket_side": (1003, 108, 1138, 362),
             "swimsuit_front": (1150, 100, 1262, 366), "swimsuit_back": (1266, 100, 1388, 366), "socks": (1392, 106, 1580, 556),
             "wig": (1590, 120, 1835, 660), "frills": (462, 470, 708, 548), "scarf": (742, 436, 860, 590),
             "gloves": (918, 466, 1056, 552), "boots_front": (1092, 432, 1182, 604), "boots_side": (1206, 432, 1350, 604)}
    for name, box in crops.items():
        part = new.crop(box)
        scale = min(768 / max(part.size), 3.0)
        part = part.resize((max(int(part.width * scale / 16), 1) * 16, max(int(part.height * scale / 16), 1) * 16), Image.LANCZOS)
        part.save(folder / f"target_{name}.png")
    for view in ("front", "left", "back"):
        klein.body_template(SHEET, view).save(folder / f"body_{view}.png")
    klein.three_views(SHEET).save(folder / "body_three.png")
    print("inputs written to", folder)


def _reference(path: str, megapixels: float) -> Image.Image:
    picture = Image.open(SPIKE / path)
    return klein.fit_reference(picture, megapixels) if megapixels > 0 else klein.flat(picture)


def run_jobs(jobs: list[dict]) -> None:
    log = SPIKE / "log.jsonl"
    for job in jobs:
        out = SPIKE / job["out"]
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        references = [_reference(path, float(job.get("ref_mp", 0))) for path in job.get("refs", [])]
        before = vram()
        picture, seconds = klein.timed(job["text"], references, tuple(job.get("size", (1024, 1024))), int(job.get("seed", 1)),
                                       steps=int(job.get("steps", 4)), cfg=float(job.get("cfg", 1.0)), negative=job.get("negative", ""),
                                       options=job.get("options"))
        picture.save(out)
        entry = dict(job, seconds=round(seconds, 1), vram_before=before, vram_after=vram(), time=time.strftime("%H:%M:%S"))
        with open(log, "a", encoding="utf-8") as file:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"{seconds:6.1f} s  vram {before}->{entry['vram_after']}  {job['out']}", flush=True)


def _font(size: int):
    for name in ("malgun.ttf", "meiryo.ttc", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def contact(path: str | Path, rows: list[list[tuple[str, str | Image.Image | None]]], cell: int = 420, title: str = "") -> Path:
    """A contact sheet: rows of (label, picture path relative to work\\klein_spike, or a picture, or None)."""
    font, small = _font(18), _font(14)
    label_height = 44
    columns = max(len(row) for row in rows)
    top = 34 if title else 0
    sheet = Image.new("RGB", (columns * (cell + 8) + 8, top + len(rows) * (cell + label_height + 8) + 8), (236, 236, 236))
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((10, 6), title, fill=(0, 0, 0), font=font)
    for r, row in enumerate(rows):
        for c, (label, source) in enumerate(row):
            x, y = 8 + c * (cell + 8), top + 8 + r * (cell + label_height + 8)
            draw.rectangle((x, y, x + cell - 1, y + cell + label_height - 1), fill=(255, 255, 255))
            if source is not None:
                picture = source if isinstance(source, Image.Image) else (Image.open(SPIKE / source) if (SPIKE / source).exists() else None)
                if picture is not None:
                    picture = klein.flat(picture)
                    picture.thumbnail((cell, cell), Image.LANCZOS)
                    sheet.paste(picture, (x + (cell - picture.width) // 2, y + label_height + (cell - picture.height) // 2))
                else:
                    draw.text((x + 6, y + label_height + 6), "(missing)", fill=(200, 0, 0), font=small)
            lines = label.split("\n")
            for index, line in enumerate(lines[:2]):
                draw.text((x + 5, y + 3 + index * 19), line, fill=(0, 0, 0) if index == 0 else (90, 90, 90), font=small)
    path = SPIKE / path
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, "JPEG", quality=88)
    return path


def overlay(template: Image.Image, drawn: Image.Image) -> Image.Image:
    """The drawn picture with the template body's outline in red on it: where the outline runs through bare
    mannequin or beside it, the body has moved."""
    import numpy as np
    from scipy import ndimage

    drawn = drawn.convert("RGB").resize(template.size, Image.LANCZOS) if drawn.size != template.size else drawn.convert("RGB")
    body = np.asarray(template.convert("L")) < 246
    edge = body & ~ndimage.binary_erosion(body, iterations=1)
    out = np.asarray(drawn).copy()
    out[edge] = (255, 0, 0)
    return Image.fromarray(out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["inputs"]:
        inputs()
    elif sys.argv[1:2] == ["run"]:
        run_jobs(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    else:
        print(__doc__)
