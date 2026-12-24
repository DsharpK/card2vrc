"""Pictures from an instruction and reference pictures, with FLUX.2 klein 4B on this PC's ComfyUI.

klein is an "edit" model: besides the text it is shown up to a few pictures and told what to do with them
("the jacket of image 1 alone, seen from behind", "the mannequin of image 1 wearing the jacket of image 2").
The SDXL generator of sheet_gen.py cannot do that; klein in turn has no depth control, so nothing holds a body
in place but the reference picture itself (see measure_shift below for checking that).

Files (ComfyUI\\models): diffusion_models\\flux-2-klein-4b.safetensors (the distilled model: 4 steps, no
negative prompt), text_encoders\\qwen_3_4b.safetensors, vae\\flux2-vae.safetensors.

The node graph (the same as ComfyUI's own template "image_flux2_klein_image_edit_4b_distilled"):

    UNETLoader ────────────────────────────────────────────────┐
    CLIPLoader(type "flux2") ─ CLIPTextEncode(instruction) ─┬─ positive ─ ReferenceLatent x n ─┐
                                                           └─ ConditioningZeroOut ─ ReferenceLatent x n ─┐
    per reference picture: ETN_LoadImageBase64 ─ VAEEncode ─ (the latent both ReferenceLatent chains get)  │
    VAELoader ─ (VAEEncode, VAEDecode)                                                                    │
    CFGGuider(model, positive, negative, cfg 1.0) ◄───────────────────────────────────────────────────────┘
    Flux2Scheduler(steps 4, width, height) ─ sigmas ┐
    KSamplerSelect("euler") ─ sampler               ├─ SamplerCustomAdvanced ─ VAEDecode ─ PreviewImage "save"
    RandomNoise(seed) ─ noise                       │
    EmptyFlux2LatentImage(width, height) ─ latent ──┘

The reference pictures are not resized by the graph: what the caller gives is what the model sees. A picture
that is to be edited in place (a body template that must not move) is given at exactly the output size; other
references are best shrunk to about one megapixel (fit_reference) — every reference adds its pixels to the
work of each step. The order matters: the instruction speaks of "image 1", "image 2" in the order given.

With cfg above 1 the negative side is the instruction `negative` instead of zeros and every step runs twice
(the "non-distilled way"; the distilled model is not made for it).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from .sheet_gen import Comfy, _b64

MODEL = "flux-2-klein-4b.safetensors"
TEXT_ENCODER = "qwen_3_4b.safetensors"
VAE = "flux2-vae.safetensors"
URL = "http://127.0.0.1:8188"


def flat(picture: Image.Image, background=(255, 255, 255)) -> Image.Image:
    """RGB; what is transparent becomes `background` (the model knows no transparency)."""
    if picture.mode in ("RGBA", "LA", "P"):
        picture = picture.convert("RGBA")
        under = Image.new("RGBA", picture.size, tuple(background) + (255,))
        under.alpha_composite(picture)
        return under.convert("RGB")
    return picture.convert("RGB")


def fit_reference(picture: Image.Image, megapixels: float = 1.0, background=(255, 255, 255)) -> Image.Image:
    """A reference picture shrunk to about `megapixels` (never enlarged), sides a multiple of 16."""
    picture = flat(picture, background)
    scale = min((megapixels * 1_000_000 / (picture.width * picture.height)) ** 0.5, 1.0)
    width = max(int(round(picture.width * scale / 16)) * 16, 16)
    height = max(int(round(picture.height * scale / 16)) * 16, 16)
    return picture if (width, height) == picture.size else picture.resize((width, height), Image.LANCZOS)


def graph(instruction: str, references: list[Image.Image], width: int, height: int, seed: int, *, steps: int = 4, cfg: float = 1.0,
          negative: str = "", sampler: str = "euler", options: dict | None = None) -> dict:
    """The ComfyUI job for one picture (see the module's text for the nodes)."""
    options = options or {}
    if width % 16 or height % 16:
        raise ValueError(f"klein pictures have sides that are multiples of 16, not {width}x{height}")
    jobs = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": options.get("klein_model", MODEL),
                                                        "weight_dtype": options.get("klein_weight_dtype", "default")}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": options.get("klein_text_encoder", TEXT_ENCODER), "type": "flux2",
                                                        "device": options.get("klein_text_device", "default")}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": options.get("klein_vae", VAE)}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": instruction}},
        "sigmas": {"class_type": "Flux2Scheduler", "inputs": {"steps": int(steps), "width": width, "height": height}},
        "sampler": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": sampler}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "latent": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
    }
    if cfg > 1.0:
        jobs["neg"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": negative}}
    else:
        jobs["neg"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["pos", 0]}}
    positive, negative_side = ["pos", 0], ["neg", 0]
    for index, picture in enumerate(references, 1):
        jobs[f"ref{index}"] = {"class_type": "ETN_LoadImageBase64", "inputs": {"image": _b64(flat(picture))}}
        jobs[f"ref{index}_latent"] = {"class_type": "VAEEncode", "inputs": {"pixels": [f"ref{index}", 0], "vae": ["vae", 0]}}
        jobs[f"ref{index}_pos"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": positive, "latent": [f"ref{index}_latent", 0]}}
        jobs[f"ref{index}_neg"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": negative_side, "latent": [f"ref{index}_latent", 0]}}
        positive, negative_side = [f"ref{index}_pos", 0], [f"ref{index}_neg", 0]
    jobs["guider"] = {"class_type": "CFGGuider", "inputs": {"model": ["unet", 0], "positive": positive, "negative": negative_side, "cfg": float(cfg)}}
    jobs["sample"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler", 0],
                                                                         "sigmas": ["sigmas", 0], "latent_image": ["latent", 0]}}
    jobs["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}}
    # Not SaveImage: the picture goes to ComfyUI\temp (emptied when ComfyUI starts), the caller keeps what it wants.
    jobs["save"] = {"class_type": "PreviewImage", "inputs": {"images": ["decode", 0]}}
    return jobs


def edit(instruction: str, references: list[Image.Image] | tuple = (), size: tuple[int, int] = (1024, 1024), seed: int = 0, *,
         steps: int = 4, cfg: float = 1.0, negative: str = "", options: dict | None = None, comfy: Comfy | None = None,
         timeout: float = 1800.0) -> Image.Image:
    """One picture of `size` (width, height) drawn by klein after `instruction`.

    `references`: zero or more PIL pictures, "image 1", "image 2" ... of the instruction, shown to the model as
    they are (see fit_reference). None: a picture from the text alone. The same seed, instruction and pictures
    give the same picture again."""
    options = options or {}
    comfy = comfy or Comfy(options.get("url", URL))
    if not comfy.alive():
        raise RuntimeError(f"ComfyUI is not running at {comfy.url}. Start it and try again.")
    return comfy.run(graph(instruction, list(references), int(size[0]), int(size[1]), seed, steps=steps, cfg=cfg, negative=negative,
                           options=options), timeout=timeout)


def timed(*args, **kwargs) -> tuple[Image.Image, float]:
    """edit(), and the seconds it took (queueing, loading and drawing, as the caller waits for them)."""
    started = time.time()
    picture = edit(*args, **kwargs)
    return picture, time.time() - started


# ---- did the body stay where it was? --------------------------------------------------------------------

def _fit_shift(points: np.ndarray, distance: np.ndarray, reach: int) -> tuple[int, int, float]:
    """The whole-pixel shift (dx, dy) at which outline `points` (rows, columns) lie nearest to a drawn outline whose
    distance map is `distance`, and their mean distance to it there. Of nearly equal shifts the smallest is taken
    (a straight limb looks the same a few pixels along itself)."""
    height, width = distance.shape
    best = (0, 0, float("inf"))
    shifts = sorted(((dx, dy) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)), key=lambda s: abs(s[0]) + abs(s[1]))
    for dx, dy in shifts:
        rows = np.clip(points[:, 0] + dy, 0, height - 1)
        columns = np.clip(points[:, 1] + dx, 0, width - 1)
        error = float(distance[rows, columns].mean())
        if error < best[2] - 0.15:
            best = (dx, dy, error)
    return best


def measure_shift(template: Image.Image, drawn: Image.Image, *, grey_tolerance: int = 22, reach: int = 16) -> dict:
    """How far the body of a dressed-mannequin picture has moved against the body template it was drawn over.

    Both pictures show a figure on white. Compared is the figure's outline, and only where the drawn picture still
    shows bare mannequin (grey like the template, no cloth within a few pixels): for every such point of the
    template's outline, the distance to the nearest point of the drawn figure's outline. The 3D step projects the
    picture onto the body, so an outline that is some pixels off is cloth painted beside the limb.

    Returns, in pixels of the template's size:
      "outline": {"median", "p90", "p95", "max": distances over all comparable outline points, "coverage": the share of
                  the template's outline that was comparable},
      "parts": {head, hands, trunk, thighs, lower_legs, feet: {"dx", "dy": the shift that fits the part's outline best, "error":
                the mean distance left after it, "coverage"}} — parts with under a quarter of their outline bare
                are left out,
      "whole": {"dx", "dy", "match"}: the shift of the whole silhouette (clothes widen it: gross moves only),
      "bare": the share of the template's body area that is still bare mannequin,
      "worst": the largest |dx| or |dy| among the parts.
    Grey clothes that lie tight on the body (grey stockings) cannot be told from the mannequin and count as bare."""
    from scipy import ndimage

    base = np.asarray(template.convert("RGB")).astype(np.int16)
    picture = np.asarray(drawn.convert("RGB").resize(template.size, Image.LANCZOS) if drawn.size != template.size else drawn.convert("RGB")).astype(np.int16)
    body = ndimage.binary_fill_holes(base.min(axis=2) < 246)      # a highlight on the body is not a hole in it
    figure = ndimage.binary_fill_holes(picture.min(axis=2) < 240)
    spread = picture.max(axis=2) - picture.min(axis=2)
    bare = figure & (spread <= grey_tolerance) & (picture.mean(axis=2) > 70)      # grey or white, not black: mannequin
    cloth = figure & ~bare
    body_edge = body & ~ndimage.binary_erosion(body)
    figure_edge = figure & ~ndimage.binary_erosion(figure)
    distance = ndimage.distance_transform_edt(~figure_edge)
    # Comparable: bare mannequin right there, and no cloth within 6 pixels.
    comparable = body_edge & ndimage.binary_dilation(bare, iterations=3) & ~ndimage.binary_dilation(cloth, iterations=6)
    rows = np.nonzero(body.any(axis=1))[0]
    top, tall = int(rows[0]), int(rows[-1] - rows[0])
    columns = np.nonzero(body.any(axis=0))[0]
    left, wide = int(columns[0]), int(columns[-1] - columns[0])

    def box(y0: float, y1: float, x0: float = 0.0, x1: float = 1.0) -> np.ndarray:
        mask = np.zeros_like(body)
        mask[top + int(tall * y0): top + int(tall * y1) + 1, left + int(wide * x0): left + int(wide * x1) + 1] = True
        return mask

    # Parts by where they are in the figure's box (an A-pose template: head on top, hands at the sides, feet below).
    zones = {"head": box(0.0, 0.14), "feet": box(0.90, 1.0), "lower_legs": box(0.68, 0.90)}
    if wide > tall * 0.45:      # front or back view: the hands stand out at the sides
        zones["hand_left_of_picture"] = box(0.28, 0.56, 0.0, 0.18)
        zones["hand_right_of_picture"] = box(0.28, 0.56, 0.82, 1.0)
        zones["trunk"] = box(0.14, 0.45, 0.3, 0.7)
        zones["thighs"] = box(0.45, 0.68, 0.25, 0.75)
    else:
        # Without these a side view passed whose whole leg and buttock stood 7 px off under a long stocking: head
        # and lower legs were in place, and the outline's median hides what a third of the points do.
        zones["trunk"] = box(0.14, 0.45)
        zones["thighs"] = box(0.45, 0.68)
    values = distance[comparable]
    out = {"size": list(template.size), "bare": round(float((bare & body).sum() / max(body.sum(), 1)), 3),
           "outline": {"median": round(float(np.median(values)), 2) if len(values) else None,
                       "p90": round(float(np.percentile(values, 90)), 2) if len(values) else None,
                       "p95": round(float(np.percentile(values, 95)), 2) if len(values) else None,
                       "max": round(float(values.max()), 2) if len(values) else None,
                       "coverage": round(float(comparable.sum() / max(body_edge.sum(), 1)), 3)},
           "parts": {}}
    worst = 0
    for name, zone in zones.items():
        points = np.argwhere(comparable & zone)
        coverage = len(points) / max(int((body_edge & zone).sum()), 1)
        if coverage < 0.25 or len(points) < 30:
            continue
        dx, dy, error = _fit_shift(points, distance, reach)
        out["parts"][name] = {"dx": dx, "dy": dy, "error": round(error, 2), "coverage": round(coverage, 3)}
        worst = max(worst, abs(dx), abs(dy))
    # The whole silhouette, at half size for speed.
    small_body, small_figure = body[::2, ::2], figure[::2, ::2]
    best = (0, 0, -1.0)
    for dy in range(-reach // 2, reach // 2 + 1):
        for dx in range(-reach // 2, reach // 2 + 1):
            moved = np.roll(np.roll(small_figure, -dy, axis=0), -dx, axis=1)
            score = 2.0 * (small_body & moved).sum() / max(small_body.sum() + moved.sum(), 1)
            if score > best[2] + 0.002:
                best = (dx * 2, dy * 2, float(score))
    out["whole"] = {"dx": best[0], "dy": best[1], "match": round(best[2], 3)}
    out["worst"] = worst
    return out


def cut_layer(template: Image.Image, drawn: Image.Image, *, difference: int = 26, clean: int = 1, slack: int = 0) -> Image.Image:
    """RGBA of what a dressed-mannequin picture shows besides the mannequin: the pixels that differ from the body
    template it was drawn over (cloth is transparent where the picture is still the bare template or white).

    `slack`: pixels the redrawn mannequin may have moved. A pixel then counts as unchanged when its colour lies
    within what the template shows anywhere that near (between the darkest and the lightest), so a body that sits
    two or three pixels off leaves no sliver of its outline in the layer. The price: white or light grey cloth
    within `slack` pixels of the body's outline is lost with it.

    Works when klein left the bare mannequin as it was (see mannequin_kept): the model redraws the whole picture,
    and in some pictures it darkens the mannequin — those cannot be cut this way. Light grey cloth lying on the
    light grey body differs too little and gets holes; the head is cut off (klein redraws it as a plain egg)."""
    from scipy import ndimage

    base = np.asarray(template.convert("RGB")).astype(np.int16)
    picture = drawn.convert("RGB").resize(template.size, Image.LANCZOS) if drawn.size != template.size else drawn.convert("RGB")
    pixels = np.asarray(picture).astype(np.int16)
    body = ndimage.binary_fill_holes(base.min(axis=2) < 246)
    # Against the template, blurred a little on both sides: klein's lines are softer than the render's.
    soft_base = ndimage.uniform_filter(base.astype(np.float32), size=(3, 3, 1))
    soft = ndimage.uniform_filter(pixels.astype(np.float32), size=(3, 3, 1))
    if slack > 0:
        size = (2 * slack + 1, 2 * slack + 1, 1)
        low, high = ndimage.minimum_filter(soft_base, size=size), ndimage.maximum_filter(soft_base, size=size)
        changed = ((soft < low - difference) | (soft > high + difference)).any(axis=2)
    else:
        changed = np.abs(soft - soft_base).max(axis=2) > difference
    cloth = changed & ((pixels.min(axis=2) < 240) | body)
    # Not the head: everything above the neck (the narrowest row between the head's widest and the shoulders).
    rows = np.nonzero(body.any(axis=1))[0]
    widths = body.sum(axis=1)
    top, tall = int(rows[0]), int(rows[-1] - rows[0])
    neck = top + int(tall * 0.08) + int(np.argmin(widths[top + int(tall * 0.08): top + int(tall * 0.20)]))
    cloth[:neck] = False
    if clean:
        cloth = ndimage.binary_opening(cloth, iterations=clean)
        cloth = ndimage.binary_closing(cloth, iterations=clean + 1)
        labels, count = ndimage.label(cloth)
        if count:
            sizes = ndimage.sum(cloth, labels, range(1, count + 1))
            cloth = np.isin(labels, 1 + np.nonzero(sizes >= max(cloth.size * 0.0003, 30))[0])
    return Image.fromarray(np.dstack([np.asarray(picture), (cloth * 255).astype(np.uint8)]), "RGBA")


def mannequin_kept(template: Image.Image, drawn: Image.Image) -> float:
    """How much the bare mannequin's grey has changed where the picture still shows it: the median difference
    (0-255) over the body's pixels that are still grey. Under about 8 the picture can be cut with cut_layer."""
    base = np.asarray(template.convert("RGB")).astype(np.int16)
    pixels = np.asarray(drawn.convert("RGB").resize(template.size, Image.LANCZOS) if drawn.size != template.size else drawn.convert("RGB")).astype(np.int16)
    body = base.min(axis=2) < 246
    grey = body & ((pixels.max(axis=2) - pixels.min(axis=2)) <= 22) & (pixels.mean(axis=2) > 70)
    if grey.sum() < 100:
        return 255.0
    return float(np.median(np.abs(pixels[grey] - base[grey]).max(axis=1)))


def body_template(folder: str | Path, view: str = "front", height: int = 1024, background=(255, 255, 255)) -> Image.Image:
    """A sheet folder's body picture (template\\body_<view>.png) as klein is shown it: RGB on white, `height` high,
    the width a multiple of 16 (the template's 2048-pixel pictures are 1376 and 864 wide: 688 and 432 at 1024)."""
    picture = flat(Image.open(Path(folder) / "template" / f"body_{view}.png"), background)
    width = int(round(picture.width * height / picture.height / 16)) * 16
    return picture.resize((width, height), Image.LANCZOS)


def three_views(folder: str | Path, height: int = 1024, views=("front", "left", "back")) -> Image.Image:
    """The body pictures side by side, as sheet_gen lays a turnaround out (1808x1024 at height 1024)."""
    cells = [body_template(folder, view, height) for view in views]
    sheet = Image.new("RGB", (sum(cell.width for cell in cells), height), (255, 255, 255))
    x = 0
    for cell in cells:
        sheet.paste(cell, (x, 0))
        x += cell.width
    return sheet


# ---- a mannequin in a key colour ---------------------------------------------------------------------------
# The grey mannequin on white cannot be told from white or light grey cloth (a white shirt on it leaves holes
# when the layer is cut, white cuffs are lost). Shown in a colour the outfit does not have, on a pale backdrop
# of the same hue, it can: whatever is not of that hue is cloth, wherever the body has moved to.

KEYS = {"green": (0.42, 1.0, 0.52), "magenta": (1.0, 0.42, 0.88), "blue": (0.42, 0.62, 1.0)}      # the body's colour per unit of its grey
KEY_PALE = 0.68          # the backdrop: white mixed this far towards the key colour's hue


def keyed(picture: Image.Image, key: str = "green") -> Image.Image:
    """A grey-on-white body template in a key colour: the body keeps its shading, the white becomes a pale tone of
    the same hue."""
    factor = np.array(KEYS[key], dtype=np.float32)
    grey = np.asarray(picture.convert("L")).astype(np.float32)
    body = grey < 246
    colour = grey[..., None] * factor
    pale = 255.0 * (factor + (1.0 - factor) * KEY_PALE)
    out = np.where(body[..., None], colour, pale[None, None, :])
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def _key_hue(key: str) -> float:
    import colorsys

    return colorsys.rgb_to_hsv(*KEYS[key])[0] * 360.0


def _hue_saturation(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(hue in degrees, saturation, value) of float RGB 0..1."""
    high, low = pixels.max(axis=2), pixels.min(axis=2)
    spread = high - low
    safe = np.maximum(spread, 1e-6)
    red, green, blue = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    hue = np.where(high == red, ((green - blue) / safe) % 6.0, np.where(high == green, (blue - red) / safe + 2.0, (red - green) / safe + 4.0)) * 60.0
    return hue, spread / np.maximum(high, 1e-6), high


def pick_key(pictures, reach: float = 40.0) -> str:
    """The key colour the given pictures (the illustration, or the part pictures) have least of: the share of
    their coloured pixels within `reach` degrees of each key's hue decides. An outfit with a green scarf gets a
    magenta mannequin."""
    share = {key: 0.0 for key in KEYS}
    for picture in pictures if isinstance(pictures, (list, tuple)) else [pictures]:
        small = flat(picture).copy()
        small.thumbnail((384, 384))
        hue, saturation, value = _hue_saturation(np.asarray(small).astype(np.float32) / 255.0)
        coloured = (saturation > 0.22) & (value > 0.18)
        for key in KEYS:
            near = np.abs((hue - _key_hue(key) + 180.0) % 360.0 - 180.0) <= reach
            share[key] += float((near & coloured).sum()) / max(coloured.size, 1)
    # Of nearly equal keys magenta first: klein keeps a magenta body as it is, a green one it redraws paler with
    # dark shaded edges (those edges were the "grey slivers" in the cut layers of the green runs).
    order = ("magenta", "green", "blue")
    least = min(share.values())
    return next(key for key in order if share[key] <= least + 0.004)


def key_parts(picture: Image.Image, key: str = "green", tolerance: float = 32.0, template: Image.Image | None = None, slack: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """(body, backdrop): where a picture drawn over a keyed template still shows the mannequin, and where the
    backdrop. By hue (within `tolerance` degrees of the key's) and saturation; the backdrop is the paler of the two.

    `template` (the grey one, same size): the body must also be about as bright as the mannequin is there
    (within `slack` pixels). See-through cloth - a black mesh sleeve - shows the key colour too, only darker:
    without this it counts as bare body and is lost from the cut."""
    from scipy import ndimage

    pixels = np.asarray(picture.convert("RGB")).astype(np.float32) / 255.0
    hue, saturation, high = _hue_saturation(pixels)
    factor = KEYS[key]
    near = np.abs((hue - _key_hue(key) + 180.0) % 360.0 - 180.0) <= tolerance
    body_saturation = 1.0 - min(factor)
    pale_saturation = body_saturation * (1.0 - KEY_PALE)
    middle = (body_saturation + pale_saturation) / 2.0
    body = near & (saturation >= middle)
    backdrop = near & (saturation >= pale_saturation * 0.45) & (saturation < middle) & (high > 0.6)
    if template is not None:
        grey = np.asarray(template.convert("L").resize(picture.size, Image.LANCZOS)).astype(np.float32) / 255.0
        figure = grey < 246 / 255.0
        darkest = ndimage.minimum_filter(np.where(figure, grey, 1.0), size=2 * slack + 1)
        floor = np.where(ndimage.binary_dilation(figure, iterations=slack), darkest * 0.72, float(grey[figure].min()) * 0.85)
        body &= high >= floor
    return body, backdrop


def despill(pixels: np.ndarray, key: str) -> np.ndarray:
    """uint8 RGB with the key colour's surplus taken out (green: no greener than its red or blue): cloth the
    mannequin shone through keeps its darkness but not the tint."""
    out = pixels.astype(np.int16)
    strong = [index for index, value in enumerate(KEYS[key]) if value >= 0.8]
    weak = [index for index in range(3) if index not in strong]
    surplus = np.clip(out[..., strong].min(axis=2) - out[..., weak].max(axis=2), 0, 255)
    for index in strong:
        out[..., index] -= surplus
    return np.clip(out, 0, 255).astype(np.uint8)


def unkeyed(picture: Image.Image, key: str = "green", template: Image.Image | None = None) -> Image.Image:
    """A picture drawn over a keyed template as it would look on the grey template: the mannequin grey again, the
    backdrop white, the cloth as it is (without the key's tint) - for measure_shift and mannequin_kept, which know grey, and for people."""
    body, backdrop = key_parts(picture, key, template=template)
    raw = np.asarray(picture.convert("RGB"))
    pixels = despill(raw, key)
    strongest = int(np.argmax(KEYS[key]))
    grey = np.minimum(raw[..., strongest], 245)
    pixels[body] = grey[body][:, None]
    pixels[backdrop] = 255
    return Image.fromarray(pixels, "RGB")


def cut_keyed(drawn: Image.Image, key: str = "green", template: Image.Image | None = None, clean: int = 1) -> Image.Image:
    """RGBA of what a picture drawn over a keyed template shows besides mannequin and backdrop. `template` (the
    grey one): the head is cut off above its neck, as cut_layer does, and see-through cloth is told from the body."""
    from scipy import ndimage

    body, backdrop = key_parts(drawn, key, template=template)
    cloth = ~(body | backdrop)
    if template is not None:
        figure = ndimage.binary_fill_holes(np.asarray(template.convert("L").resize(drawn.size, Image.LANCZOS)) < 246)
        rows = np.nonzero(figure.any(axis=1))[0]
        widths = figure.sum(axis=1)
        top, tall = int(rows[0]), int(rows[-1] - rows[0])
        neck = top + int(tall * 0.08) + int(np.argmin(widths[top + int(tall * 0.08): top + int(tall * 0.20)]))
        cloth[:neck] = False
    if clean:
        cloth = ndimage.binary_opening(cloth, iterations=clean)
        cloth = ndimage.binary_closing(cloth, iterations=clean)
        labels, count = ndimage.label(cloth)
        if count:
            sizes = ndimage.sum(cloth, labels, range(1, count + 1))
            cloth = np.isin(labels, 1 + np.nonzero(sizes >= max(cloth.size * 0.0003, 30))[0])
    return Image.fromarray(np.dstack([despill(np.asarray(drawn.convert("RGB")), key), (cloth * 255).astype(np.uint8)]), "RGBA")


# ---- colour (for shifting a drawn part towards a wanted colour; parts_gen.recoloured) -------------------------

def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """CIE L*a*b* (D65) of sRGB values 0..255 (any shape ending in 3): L 0..100, a and b about -110..110."""
    value = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    matrix = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = linear @ matrix.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216.0 / 24389.0, np.cbrt(xyz), (24389.0 / 27.0 * xyz + 16.0) / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """uint8 sRGB of CIE L*a*b* values (clipped to what a screen can show)."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    f = np.stack([fy + lab[..., 1] / 500.0, fy, fy - lab[..., 2] / 200.0], axis=-1)
    xyz = np.where(f ** 3 > 216.0 / 24389.0, f ** 3, (116.0 * f - 16.0) * 27.0 / 24389.0) * np.array([0.95047, 1.0, 1.08883])
    matrix = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]])
    linear = np.clip(xyz @ matrix.T, 0.0, 1.0)
    value = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)
    return np.clip(np.round(value * 255.0), 0, 255).astype(np.uint8)


def figure_mask(picture: Image.Image) -> np.ndarray:
    """Where a character illustration shows the character: its alpha when it has one, else everything that is not
    the flat background (the colour of the picture's border, as far as it reaches in from the border)."""
    from scipy import ndimage

    if picture.mode in ("RGBA", "LA", "P"):
        alpha = np.asarray(picture.convert("RGBA").getchannel("A"))
        if (alpha < 128).mean() > 0.02:
            return alpha >= 128
    pixels = np.asarray(picture.convert("RGB")).astype(np.int16)
    border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    ground = np.median(border, axis=0)
    like = np.abs(pixels - ground).max(axis=2) <= 22
    labels, _ = ndimage.label(like)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return ~np.isin(labels, edge[edge > 0])
