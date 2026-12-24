"""Test sheets for kk2vrc/parts.py that are NOT made by its own composer (used by scripts/dev_parts.py).

The composer's sheets all look alike, so reading them back proves little about other people's sheets. This
draws breakdown sheets by hand with PIL, in another layout and with things the composer never draws: garments
in flat white with only an outline, two rows of pictures in one panel, a thick dark frame, a short wide
sheet whose title is as tall as a small picture. Where every picture stands is known, so a reading can be
checked for WHICH picture it saved under a name, not only for the names.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK, TEAL, GREY, RED, RULE, LINE = (30, 41, 59), (15, 118, 110), (90, 100, 115), (205, 30, 45), (51, 65, 85), (205, 212, 224)
FONTS = Path("C:/Windows/Fonts")


def font(size: int, bold: bool = False):
    """A face with Japanese and Korean glyphs; what Windows has."""
    for name in (("YuGothB.ttc", "meiryob.ttc", "malgunbd.ttf") if bold else ("YuGothM.ttc", "meiryo.ttc", "malgun.ttf")):
        if (FONTS / name).is_file():
            return ImageFont.truetype(str(FONTS / name), size)
    return ImageFont.load_default()


def korean_font(size: int, bold: bool = False):
    name = FONTS / ("malgunbd.ttf" if bold else "malgun.ttf")
    return ImageFont.truetype(str(name), size) if name.is_file() else font(size, bold)


def _garment(points, size, fill, outline, line, extra=None) -> Image.Image:
    """A flat-coloured garment from a polygon (0..1 coordinates), drawn three times as large and shrunk for soft edges."""
    width, height = size
    big = Image.new("RGBA", (width * 3, height * 3), (0, 0, 0, 0))
    draw = ImageDraw.Draw(big)
    scaled = [(4 + x * (width * 3 - 9), 4 + y * (height * 3 - 9)) for x, y in points]
    draw.polygon(scaled, fill=tuple(fill) + (255,))
    if extra:
        extra(draw, width * 3, height * 3)
    if outline:
        draw.line(scaled + scaled[:2], fill=tuple(outline) + (255,), width=line * 3, joint="curve")
    return big.resize((width, height), Image.LANCZOS)


SHIRT = [(0.16, 0), (0.84, 0), (1, 0.2), (0.86, 0.31), (0.78, 0.25), (0.78, 1), (0.22, 1), (0.22, 0.25), (0.14, 0.31), (0, 0.2)]
SKIRT = [(0.32, 0), (0.68, 0), (1, 0.88), (0.84, 1), (0.16, 1), (0, 0.88)]


def shirt(fill=(255, 255, 255), outline=(40, 42, 54), line=3, seam=True, shade=False, size=(240, 280)) -> Image.Image:
    def extra(draw, width, height):
        if shade:
            draw.polygon([(0.24 * width, 0.7 * height), (0.76 * width, 0.62 * height), (0.76 * width, 0.985 * height), (0.24 * width, 0.985 * height)],
                         fill=(226, 230, 240, 255))
        if seam and outline:
            draw.line([(width / 2, 8), (width / 2, height - 8)], fill=tuple(outline) + (255,), width=5)
            for step in (0.2, 0.38, 0.56, 0.74):
                draw.ellipse([width / 2 - 12, step * height - 12, width / 2 + 12, step * height + 12], outline=tuple(outline) + (255,), width=4)
    return _garment(SHIRT, size, fill, outline, line, extra)


def skirt(fill=(255, 255, 255), outline=(40, 42, 54), line=3, pleats=True, size=(230, 200)) -> Image.Image:
    def extra(draw, width, height):
        if pleats and outline:
            for top, bottom in ((0.42, 0.3), (0.5, 0.5), (0.58, 0.7)):
                draw.line([(top * width, 8), (bottom * width, height - 10)], fill=tuple(outline) + (255,), width=4)
    return _garment(SKIRT, size, fill, outline, line, extra)


def cutout(parts_dir: Path, folder_word: str, view: str, height: int) -> Image.Image:
    """A cut-out of the example (by a word of its folder name), scaled to a height."""
    folder = next(f for f in sorted(parts_dir.iterdir()) if f.is_dir() and folder_word in f.name)
    image = Image.open(folder / f"{view}.png").convert("RGBA")
    return image.convert("RGBa").resize((max(int(image.width * height / image.height), 2), height), Image.LANCZOS).convert("RGBA")


def draw_sheet(path: Path, panels: list[dict], size: tuple, cols: int, title: str, paper=(255, 255, 255), frame=None, margin=None,
               title_size: int = 44, korean: bool = False) -> dict:
    """Draw a sheet. -> {"parts": truth for parts.compare, "places": {id: {view: box}}, "solid": {(id, view): (x, y, mask)}}

    panels: [{"name": str, "rows": [[(view, image, caption, guessed, count), ...], ...], "notes": [(text, guessed)]}]
    frame: (thickness, colour) drawn around the sheet; margin: (pixels, colour) added around everything.
    """
    make = korean_font if korean else font
    width, height = size
    sheet = Image.new("RGB", size, paper)
    draw = ImageDraw.Draw(sheet)
    title_font, head_font, small = make(title_size, True), make(30, True), make(21)
    edge = 40
    draw.text((edge, 22), title, font=title_font, fill=INK)
    top = 22 + title_size + 30
    bottom = height - 64
    draw.rectangle([edge, top - 12, width - edge, top - 10], fill=RULE)
    draw.rectangle([edge, bottom + 6, width - edge, bottom + 8], fill=RULE)
    legend = "빨간 글씨는 추정한 부분입니다." if korean else "赤字は原画から推定した箇所を示します。"
    draw.text((width - edge - draw.textlength(legend, font=small), bottom + 22), legend, font=small, fill=RED)
    rows = -(-len(panels) // cols)
    cell_width, cell_height = (width - 2 * edge) / cols, (bottom - top) / rows
    for row in range(1, rows):
        y = int(top + row * cell_height)
        draw.rectangle([edge + 12, y, width - edge - 12, y + 1], fill=LINE)
    for column in range(1, cols):
        x = int(edge + column * cell_width)
        for row in range(rows):
            draw.rectangle([x, int(top + row * cell_height) + 12, x + 1, int(top + (row + 1) * cell_height) - 12], fill=LINE)
    truth = {"parts": []}
    places: dict = {}
    solid: dict = {}
    for index, panel in enumerate(panels):
        number = f"{index + 1:02d}"
        x0, y0 = edge + (index % cols) * cell_width, top + (index // cols) * cell_height
        total = draw.textlength(number + "  " + panel["name"], font=head_font)
        x = x0 + (cell_width - total) / 2
        draw.text((x, y0 + 14), number, font=head_font, fill=TEAL)
        draw.text((x + draw.textlength(number + "  ", font=head_font), y0 + 14), panel["name"], font=head_font, fill=INK)
        y = y0 + 14 + 30 + 26
        entry = {"id": number, "use": True, "views": {}, "notes": [{"text": text, "guessed": guessed} for text, guessed in panel.get("notes", [])]}
        for row in panel["rows"]:
            gap = 46
            row_width = sum(item[1].width for item in row) + gap * (len(row) - 1)
            row_height = max(item[1].height for item in row)
            x = x0 + (cell_width - row_width) / 2
            for view, image, caption, guessed, *more in row:
                px, py = int(x), int(y + row_height - image.height)
                sheet.paste(image, (px, py), image)
                alpha = np.asarray(image.getchannel("A"))
                ys, xs = np.nonzero(alpha > 40)
                places.setdefault(number, {})[view] = [px + int(xs.min()), py + int(ys.min()), px + int(xs.max()) + 1, py + int(ys.max()) + 1]
                solid[(number, view)] = (px, py, alpha > 200)
                entry["views"][view] = {"guessed": guessed, "count": more[0] if more else 1}
                if caption:
                    draw.text((x + image.width / 2 - draw.textlength(caption, font=small) / 2, y + row_height + 8), caption, font=small,
                              fill=RED if guessed else GREY)
                x += image.width + gap
            y += row_height + 8 + 21 + 24
        for text, guessed in panel.get("notes", []):
            draw.text((x0 + (cell_width - draw.textlength(text, font=small)) / 2, y), text, font=small, fill=RED if guessed else GREY)
            y += 28
        truth["parts"].append(entry)
    moved = 0
    if frame:
        ImageDraw.Draw(sheet).rectangle([0, 0, width - 1, height - 1], outline=frame[1], width=frame[0])
    if margin:
        moved = margin[0]
        larger = Image.new("RGB", (width + 2 * moved, height + 2 * moved), margin[1])
        larger.paste(sheet, (moved, moved))
        sheet = larger
    if moved:
        places = {number: {view: [box[0] + moved, box[1] + moved, box[2] + moved, box[3] + moved] for view, box in views.items()}
                  for number, views in places.items()}
        solid = {key: (x + moved, y + moved, mask) for key, (x, y, mask) in solid.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return {"parts": truth["parts"], "places": places, "solid": solid}


def body_kept(parts_dir: Path, part: dict, view: str, solid: tuple) -> float:
    """How much of a drawn garment's body (its opaque pixels, a few pixels in from the edge) is opaque in the cut-out."""
    from scipy import ndimage

    px, py, mask = solid
    saved = part["views"].get(view)
    if saved is None:
        return 0.0
    image = Image.open(parts_dir / part["folder"] / saved["file"]).convert("RGBA")
    alpha = np.asarray(image.getchannel("A"))
    box = saved["box"]
    edge_x, edge_y = (image.width - (box[2] - box[0])) // 2, (image.height - (box[3] - box[1])) // 2
    inner = ndimage.binary_erosion(mask, iterations=4)
    ys, xs = np.nonzero(inner)
    cx, cy = xs + px - box[0] + edge_x, ys + py - box[1] + edge_y
    inside = (cx >= 0) & (cy >= 0) & (cx < image.width) & (cy < image.height)
    if not len(xs):
        return 0.0
    kept = np.zeros(len(xs), bool)
    kept[inside] = alpha[cy[inside], cx[inside]] > 200
    return float(kept.mean())
