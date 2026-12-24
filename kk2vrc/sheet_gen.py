"""Drawing a sheet (see sheet.py) from one illustration, with the image generator on this PC.

Nothing here leaves the PC and nothing asks an AI service: the tags come from a local tagger, the pictures
from a local ComfyUI. What it makes is a turnaround sheet per layer of clothing: one finished picture that
shows the character from the front, the side and the back, standing with the arms lowered, drawn over the
avatar's own body so that every pixel is a known place on it.

How a sheet is drawn:
  1. the avatar's body from the three sides is laid out in one wide picture as a depth map; the generator
     must keep the bodies where they are, and because the three figures are painted in one go they wear the
     same clothes;
  2. each figure is then redrawn alone at twice the size, starting from the first picture, for clean detail;
  3. the layers under the outfit (underwear, legwear ...) are made from the outfit's sheet by painting the
     bodies again and keeping the heads, so that all layers show the same character;
  4. the cloth is cut out of every picture: what is neither background, nor head, nor skin.
The pictures are plain PNG files, meant to be looked at and corrected in a paint program before the 3D step.
"""
from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import raster, sheet
from .fit import SEGMENTS, Fitter
from .profile import Profile

VIEWS = ("front", "left", "back")     # as they stand side by side in a turnaround picture
QUALITY = "masterpiece, best quality, newest, absurdres, highres"
SHEET_TAGS = "1girl, solo, multiple views, turnaround, front view, from side, from behind"
VIEW_TAGS = {"front": "1girl, solo, front view, looking at viewer", "left": "1girl, solo, from side, profile", "back": "1girl, solo, from behind, facing away"}
POSE_TAGS = "standing, full body, arms at sides, straight-on, (white background:1.2), simple background, short hair, game cg, detailed"
NEGATIVE = ("long hair, very long hair, hair over shoulder, tail, text, watermark, signature, logo, english text, color guide, color palette, inset, close-up, "
            "extra heads, shadow, gradient background, dynamic pose, perspective, foreshortening, holding, weapon, bag, extra limbs, chibi, flat color, "
            "sketch, lineart, worst quality, low quality, lowres, blurry, nsfw, nipples, nude")
# What a layer is asked to show, besides the tags found in the illustration.
LAYER_KINDS = {
    # The layers under the outfit are not in the illustration: they are made up, in its style.
    "underwear": {"label": "속옷", "tags": "underwear only, plain {colour} bra, plain {colour} panties, bare arms, bare legs, barefoot, bare shoulders", "keep": (), "near": 0.02, "below_neck": True},
    "leotard": {"label": "레오타드", "tags": "plain {colour} leotard, bare arms, bare legs, barefoot, bare shoulders", "keep": (), "near": 0.02, "below_neck": True},
    # Legwear keeps the outfit's own lower legs and shoes (below `same_below` metres) and is cut off above `below`.
    # `near`: these layers lie on the body, so what is drawn further from it than this (metres) is not theirs
    # (the outfit's hanging scarf showing through).
    "legwear": {"label": "양말·신발", "tags": "white leotard, bare shoulders, bare arms",
                "keep": ("thighhighs", "socks", "pantyhose", "legwear", "garter", "kneehigh", "stockings", "fishnet thighhighs", "fishnet pantyhose", "fishnet legwear",
                         "fishnet socks", "footwear", "boots", "shoes", "sandals", "thigh strap"),   # "fishnets" alone may be on the chest
                "below": 0.62, "same_below": 0.40, "near": 0.012, "near_feet": 0.06},
    "outfit": {"label": "겉옷", "tags": "", "drop": ()},
}
# Tags of the illustration that say nothing about clothes.
NOT_CLOTHES = ("hair", "eyes", "smile", "blush", "looking", "mouth", "breasts", "background", "solo", "1girl", "standing", "full body",
               "tail", "animal ear", "cat ear", "fox ear", "ears", "holding", "pose", "arm", "hand", "feet", "legs", "from ", "tongue",
               "teeth", "eyebrows", "ahoge", "bangs", "sidelocks", "twintails", "ponytail", "braid", "virtual youtuber", "tachi-e",
               "transparent", "cowboy shot", "navel", "collarbone", "thighs", "cleavage", "midriff", "fang", "cat girl", "fox girl",
               "animal", "closed", "open", "sitting", "lying", "simple", "official", "game cg", "expression", "face", "head",
               "weapon", "sword", "katana", "sheath", "scabbard", "knife", "kunai", "close-up", "lower body", "upper body", "out of frame",
               " girl", "stomach")
# Tags of the illustration that say who is wearing the clothes: the sheet shows the same character, with the hair kept short
# so that it does not hide the clothes.
CHARACTER = ("hair", "eyes", "animal ears", "cat ears", "fox ears", "dog ears", "rabbit ears", "horns", "elf", "pointy ears", "dark skin", "dark-skinned")
NOT_CHARACTER = ("long hair", "floating hair", "hair over", "hair ornament", "hair flower", "hair ribbon", "hair bow", "hair between", "medium hair",
                 "ponytail", "twintails", "braid", "hair bun", "closed eyes", "hairband")
COLOURS = ("black", "white", "blue", "red", "pink", "purple", "green", "yellow", "orange", "brown", "grey", "aqua")


# ---- tags from the illustration (local) ---------------------------------------------------------------

def tags(image: str | Path, settings: dict, threshold: float = 0.35, log=print) -> list[str]:
    """Danbooru-style tags of an illustration from the tagger model on this PC; [] if there is none."""
    folder = Path(settings.get("tagger_dir", ""))
    if not (folder / "model.onnx").exists():
        log("No local tagger (settings: tagger_dir); write the tags of the outfit in sheet.json yourself.")
        return []
    import csv

    import onnxruntime

    session = onnxruntime.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
    size = session.get_inputs()[0].shape[1]
    picture = Image.open(image).convert("RGBA")
    canvas = Image.new("RGBA", (max(picture.size),) * 2, (255, 255, 255, 255))
    canvas.alpha_composite(picture, ((canvas.width - picture.width) // 2, (canvas.height - picture.height) // 2))
    pixels = np.asarray(canvas.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.float32)[:, :, ::-1]
    scores = session.run(None, {session.get_inputs()[0].name: pixels[None]})[0][0]
    with open(folder / "selected_tags.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    found = [(float(score), row["name"].replace("_", " ")) for score, row in zip(scores, rows)
             if row["category"] == "0" and score >= threshold]
    return [name for _, name in sorted(found, reverse=True)]


# Clothes whose names happen to hold one of the words above.
ALSO_CLOTHES = ("armor", "arm guards", "arm warmers", "leg warmers", "armband", "armlet", "arm garter", "open clothes", "open jacket",
                "open shirt", "open coat", "open kimono", "open vest", "open cardigan", "open hoodie", "tailcoat", "coattails",
                "cocktail dress", "animal print", "animal hood", "mouth mask", "cleavage cutout", "navel cutout", "headband", "headdress",
                "head scarf", "handkerchief", "leg ribbon", "leg garter", "arm ribbon", "armbands", "bandaged arm", "bandaged leg")


def clothes_only(found: list[str]) -> list[str]:
    return [tag for tag in found if any(word in tag for word in ALSO_CLOTHES) or not any(word in tag for word in NOT_CLOTHES)]


def character_only(found: list[str]) -> list[str]:
    return [tag for tag in found if any(word in tag for word in CHARACTER) and not any(word in tag for word in NOT_CHARACTER)]


def settle_colours(looks: dict[str, list[str]]) -> dict[str, list[str]]:
    """The same tags, but a piece that is given different colours in different looks ("black scarf" here, "blue
    scarf" there) is named without a colour: the tagger is guessing, and a wrong colour in the prompt is obeyed."""
    seen: dict[str, set[str]] = {}
    for found in looks.values():
        for tag in found:
            colour, _, piece = tag.partition(" ")
            if colour in COLOURS and piece:
                seen.setdefault(piece, set()).add(colour)
    unsure = {piece for piece, colours in seen.items() if len(colours) > 1}
    out = {}
    for look, found in looks.items():
        mine = []
        for tag in found:
            colour, _, piece = tag.partition(" ")
            if colour in COLOURS and piece in unsure:
                tag = piece
            if tag not in mine:
                mine.append(tag)
        out[look] = mine
    return out


def merge_looks(whole: list[str], looks: dict[str, list[str]]) -> list[str]:
    """The whole illustration's tags, with what at least two closer looks agree on and the whole missed."""
    looks = settle_colours(dict(looks, **{"(whole)": list(whole)}))
    whole = looks.pop("(whole)")
    count: dict[str, int] = {}
    for found in looks.values():
        for tag in found:
            count[tag] = count.get(tag, 0) + 1
    extra = [tag for tag, times in sorted(count.items(), key=lambda item: -item[1]) if times >= 2 and tag not in whole]
    return whole + extra


def main_colour(clothes: list[str]) -> str:
    """The colour of the outfit's main piece, for the layers under it that the illustration does not show."""
    for piece in ("dress", "kimono", "shirt", "skirt", "jacket", "leotard", "bodysuit", "clothes"):
        for tag in clothes:
            words = tag.split()
            if len(words) == 2 and words[1] == piece and words[0] in COLOURS:
                return words[0]
    return "white"


def layer_prompt(kind: str, clothes: list[str]) -> str:
    rule = LAYER_KINDS[kind]
    if "keep" in rule:
        mine = [tag for tag in clothes if any(word in tag for word in rule["keep"])]
    else:
        mine = [tag for tag in clothes if not any(word in tag for word in rule["drop"])] if rule["drop"] else list(clothes)
    return ", ".join([part for part in (rule["tags"].replace("{colour}", main_colour(clothes)), ", ".join(mine)) if part])


# ---- the generator ------------------------------------------------------------------------------------

class Comfy:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def _call(self, path: str, body: dict | None = None, timeout: float = 30.0):
        request = urllib.request.Request(self.url + path, data=None if body is None else json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            return answer.read()

    def alive(self) -> bool:
        try:
            self._call("/system_stats", timeout=3)
            return True
        except (urllib.error.URLError, OSError):
            return False

    def run(self, graph: dict, timeout: float = 1200.0) -> Image.Image:
        """Run a graph whose node "save" is a SaveImage; returns its first picture."""
        try:
            job = json.loads(self._call("/prompt", {"prompt": graph}))["prompt_id"]
        except urllib.error.HTTPError as error:
            raise RuntimeError("ComfyUI refused the job: " + error.read().decode("utf-8", "replace")[:600]) from None
        started = time.time()
        while time.time() - started < timeout:
            history = json.loads(self._call(f"/history/{job}"))
            if job in history:
                entry = history[job]
                if entry.get("status", {}).get("status_str") == "error":
                    raise RuntimeError("ComfyUI failed: " + json.dumps(entry["status"].get("messages", ""))[:800])
                picture = entry["outputs"]["save"]["images"][0]
                data = self._call(f"/view?filename={picture['filename']}&subfolder={picture['subfolder']}&type={picture['type']}", timeout=60)
                return Image.open(io.BytesIO(data)).convert("RGB")
            time.sleep(1.0)
        raise RuntimeError("ComfyUI did not finish in time.")


def _b64(picture: Image.Image) -> str:
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _graph(options: dict, depth: Image.Image, positive: str, seed: int, *, start: Image.Image | None = None, redraw: float = 1.0,
           mask: Image.Image | None = None, enlarge: bool = False, reference: Image.Image | None = None) -> dict:
    """One picture of the size of `depth`.

    `start`: begin from this picture instead of from nothing, and redraw that much of it (1 = all). `mask`:
    redraw only where it is white. `enlarge`: `start` is smaller than `depth` and is enlarged to it first."""
    graph = {
        "model": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": options.get("checkpoint", "NoobAI-XL-v1.1.safetensors")}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["model", 1], "text": positive}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["model", 1], "text": options.get("negative", NEGATIVE)}},
        "depth": {"class_type": "ETN_LoadImageBase64", "inputs": {"image": _b64(depth)}},
        "control": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": options.get("depth_control", "control-lora-depth-rank256.safetensors")}},
        "apply": {"class_type": "ControlNetApplyAdvanced", "inputs": {
            "positive": ["pos", 0], "negative": ["neg", 0], "control_net": ["control", 0], "image": ["depth", 0],
            "strength": float(options.get("depth_strength", 1.2)), "start_percent": 0.0, "end_percent": float(options.get("depth_until", 1.0))}},
        "sample": {"class_type": "KSampler", "inputs": {
            "model": ["model", 0], "positive": ["apply", 0], "negative": ["apply", 1], "latent_image": ["latent", 0], "seed": seed,
            "steps": int(options.get("steps", 28)), "cfg": float(options.get("cfg", 5.5)), "sampler_name": "euler_ancestral",
            "scheduler": "normal", "denoise": float(redraw)}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["model", 2]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": "kk2vrc_sheet"}},
    }
    model, clip = ["model", 0], ["model", 1]
    if options.get("lora"):
        graph["lora"] = {"class_type": "LoraLoader", "inputs": {"model": model, "clip": clip, "lora_name": options["lora"],
                                                                 "strength_model": float(options.get("lora_strength", 0.8)),
                                                                 "strength_clip": float(options.get("lora_strength", 0.8))}}
        model, clip = ["lora", 0], ["lora", 1]
        graph["pos"]["inputs"]["clip"] = graph["neg"]["inputs"]["clip"] = clip
    if start is None:
        graph["latent"] = {"class_type": "EmptyLatentImage", "inputs": {"width": depth.width, "height": depth.height, "batch_size": 1}}
    else:
        graph["start"] = {"class_type": "ETN_LoadImageBase64", "inputs": {"image": _b64(start)}}
        pixels = ["start", 0]
        if enlarge:
            graph["enlarger"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": options.get("enlarger", "4x-AnimeSharp.pth")}}
            graph["enlarged"] = {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["enlarger", 0], "image": pixels}}
            graph["fitted"] = {"class_type": "ImageScale", "inputs": {"image": ["enlarged", 0], "upscale_method": "lanczos",
                                                                      "width": depth.width, "height": depth.height, "crop": "disabled"}}
            pixels = ["fitted", 0]
        graph["latent"] = {"class_type": "VAEEncode", "inputs": {"pixels": pixels, "vae": ["model", 2]}}
        if mask is not None:
            graph["mask"] = {"class_type": "ETN_LoadMaskBase64", "inputs": {"mask": _b64(mask)}}
            graph["masked"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["latent", 0], "mask": ["mask", 0]}}
            graph["sample"]["inputs"]["latent_image"] = ["masked", 0]
    weight = float(options.get("reference_weight", 0.0))
    if reference is not None and weight > 0:
        # Off by default: on the anime checkpoints the adapter washes the colours out and smears the lines.
        graph["ref"] = {"class_type": "ETN_LoadImageBase64", "inputs": {"image": _b64(reference)}}
        graph["ipa"] = {"class_type": "IPAdapterUnifiedLoader", "inputs": {"model": model, "preset": "PLUS (high strength)"}}
        graph["ipa_apply"] = {"class_type": "IPAdapter", "inputs": {
            "model": ["ipa", 0], "ipadapter": ["ipa", 1], "image": ["ref", 0], "weight": weight,
            "start_at": 0.0, "end_at": 0.6, "weight_type": options.get("reference_mode", "style transfer")}}
        model = ["ipa_apply", 0]
    graph["sample"]["inputs"]["model"] = model
    return graph


# ---- reading a drawn picture ----------------------------------------------------------------------------

def _background(picture: np.ndarray, tolerance: int = 26) -> np.ndarray:
    """Pixels of the plain background: of the colour the picture's edge mostly has, and connected to the edge."""
    image = Image.fromarray(picture)
    height, width = picture.shape[:2]
    edge = np.concatenate([picture[0], picture[-1], picture[:, 0], picture[:, -1]]).astype(np.int32)
    usual = np.median(edge, axis=0)
    marker = (255, 0, 255) if np.abs(usual - (255, 0, 255)).sum() > 120 else (0, 255, 0)
    seeds = [(x, y) for x in range(0, width, 12) for y in (0, height - 1)] + [(x, y) for y in range(0, height, 12) for x in (0, width - 1)]
    for seed in seeds:
        colour = image.getpixel(seed)
        if colour != marker and np.abs(np.array(colour) - usual).sum() < 60:
            ImageDraw.floodfill(image, seed, marker, thresh=tolerance)
    return (np.asarray(image) == marker).all(axis=2)


def figure_only(picture: np.ndarray, body: np.ndarray, zone: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One view's picture with everything that is not the figure painted white: the background, and whatever
    else the generator put beside the figure (colour chips, spare heads, more views of the figure). `zone`:
    where the figure's clothes and hair can be; nothing outside it is kept. Returns (picture, figure mask)."""
    from scipy import ndimage

    figure = ~_background(picture)
    if zone is not None and zone.shape == figure.shape:
        figure &= zone
    labels, count = ndimage.label(figure)
    if count:
        on_body = ndimage.sum(body, labels, range(1, count + 1))
        size = ndimage.sum(figure, labels, range(1, count + 1))
        figure = np.isin(labels, 1 + np.nonzero((on_body > 40) & (on_body > size * 0.02))[0])
    out = picture.copy()
    out[~figure] = 255
    return out, figure


def _skin_bins(picture: np.ndarray, where: np.ndarray) -> np.ndarray | None:
    """The colours the skin has, learnt from the face: a 32x32x32 table of colour cells that are skin."""
    from scipy import ndimage

    pixels = picture[where].astype(np.int32)
    warm = (pixels[:, 0] > 150) & (pixels[:, 0] >= pixels[:, 1]) & (pixels[:, 1] >= pixels[:, 2] - 4) & (pixels[:, 0] - pixels[:, 2] > 14)
    pixels = pixels[warm]
    if len(pixels) < 150:
        return None
    table = np.zeros((32, 32, 32), dtype=np.int64)
    np.add.at(table, tuple((pixels // 8).T), 1)
    bins = ndimage.binary_dilation(table >= max(3, len(pixels) // 800), iterations=1)
    # Never white: the palest skin is still warmer than white cloth.
    red, _, blue = np.meshgrid(np.arange(32), np.arange(32), np.arange(32), indexing="ij")
    return bins & (red - blue >= 2)


def _is_skin(picture: np.ndarray, bins: np.ndarray, body: np.ndarray) -> np.ndarray:
    """Skin pixels: inside the body's outline and of a colour the face has, and what is joined to such without
    a drawn line between: skin in shade (more peach) and skin in the light (nearly white).

    White cloth has the colour of lit skin; what tells them apart is the line an illustration draws around a
    piece of clothing. So the skin is grown from its sure colours and stops at lines."""
    from scipy import ndimage

    cells = picture // 8
    sure = bins[cells[..., 0], cells[..., 1], cells[..., 2]] & body
    sample = picture[sure].astype(np.float64)
    if len(sample) < 50:
        return sure
    usual = np.median(sample, axis=0)
    pixels = picture.astype(np.float32)
    total = pixels.sum(axis=2)
    red_green, green_blue = pixels[..., 0] - pixels[..., 1], pixels[..., 1] - pixels[..., 2]
    spread = red_green + green_blue
    peach = ((pixels[..., 0] > 165) & (total > usual.sum() * 0.55) & (red_green >= 0) & (red_green <= 85) & (green_blue >= -4)
             & (green_blue <= 60) & (spread > 14) & (red_green >= 0.3 * spread))
    pale = (total > usual.sum() * 0.93) & (red_green >= -3) & (green_blue >= -3) & (spread <= 40)
    may = (peach | pale | sure) & body
    # A large patch of plain white is a piece of white cloth, not skin in the light: lit skin keeps a tinge of
    # its colour, and its pure white glints are small. (Not when the skin itself is nearly as plain as white.)
    tinge = float((usual[0] - usual[1]) + (usual[1] - usual[2]))
    if tinge >= 14:
        scale = picture.shape[0] / 1.46      # pixels per metre (see raster.window_for)
        # Sheer dark cloth over skin (a see-through sleeve) is as dark as skin in shade but greyer: skin grows
        # more colourful as it darkens (measured: 44-89 where sheer cloth has 27-33). A large patch of it is cloth.
        dark = may & (total < usual.sum() * 0.78)
        dull = ndimage.binary_closing(dark & (spread < 1.7 * tinge), iterations=3) & body
        labels, count = ndimage.label(dull)
        if count:
            area = ndimage.sum(dull, labels, np.arange(1, count + 1))
            may &= ~(np.isin(labels, 1 + np.nonzero(area > 0.0006 * scale * scale)[0]) & dark)
        white = (spread <= min(10.0, 0.45 * tinge)) & (total >= 3 * 236) & body
        labels, count = ndimage.label(white)
        if count:
            area = ndimage.sum(white, labels, np.arange(1, count + 1))
            tinged = (green_blue >= 5) & (red_green >= 0) & (total > usual.sum() * 0.6)   # skin's tinge, however pale
            places = ndimage.find_objects(labels)
            for index in np.nonzero(area > 0.0006 * scale * scale)[0]:
                # A glint on skin lies in skin; cloth has its drawn outline, shading or other cloth around it.
                rows, columns = places[index]
                rows = slice(max(rows.start - 4, 0), rows.stop + 4)
                columns = slice(max(columns.start - 4, 0), columns.stop + 4)
                patch = labels[rows, columns] == index + 1
                around = ndimage.binary_dilation(patch, iterations=2) & ~patch & body[rows, columns]
                if not around.any() or tinged[rows, columns][around].mean() < 0.4:
                    may[rows, columns] &= ~patch
    # Two pixels in from every line and edge, so that a gap in a line does not let the skin run into a white shoe.
    reach = max(picture.shape[0] // 700, 1)
    core = ndimage.binary_erosion(may, iterations=reach)
    grown = ndimage.binary_propagation(sure & core, mask=core)
    return ndimage.binary_dilation(grown, iterations=reach + 1) & may


def _near_body(mark: dict, rule: dict) -> np.ndarray | None:
    """Where a layer that lies on the body may have cloth: this near the body (shoes: wider around the feet)."""
    from scipy import ndimage

    if "near" not in rule:
        return None
    scale = mark["window"].scale
    near = ndimage.binary_dilation(mark["body"], iterations=max(int(round(rule["near"] * scale)), 1))
    if "near_feet" in rule:
        near |= ndimage.binary_dilation(mark["body"], iterations=int(round(rule["near_feet"] * scale))) & (mark["height"] <= 0.15)
    return near


def cut_out(picture: np.ndarray, figure: np.ndarray, mark: dict, bins: np.ndarray | None, below: float | None = None,
            near: np.ndarray | None = None) -> np.ndarray:
    """RGBA of the cloth in one view's picture: the figure without its head and without its skin."""
    from scipy import ndimage

    cloth = figure & ~mark["head"]
    if near is not None:
        cloth &= near
    if bins is not None:
        inside = ndimage.binary_erosion(mark["body"], iterations=2)
        skin = _is_skin(picture, bins, inside)
        # A fine net or lace over skin stays whole: skin that shows only through gaps under about 8 mm is left
        # in the cloth's picture. (Cutting such small holes one by one leaves a ragged cloth.)
        fine = max(int(round(0.004 * mark["window"].scale)), 2)
        whole = ndimage.binary_closing(cloth & ~skin, iterations=fine) & cloth
        cloth &= ~skin | whole
    if below is not None:
        cloth &= mark["height"] <= below
    # The drawn outline of bare skin is neither skin nor background: thin lines that stand alone go. (Thin lines
    # that lie close together, as in fishnets or lace, stay.)
    reach = max(picture.shape[0] // 500, 2)
    thin = cloth & ~ndimage.binary_opening(cloth, iterations=reach)
    crowd = ndimage.uniform_filter(cloth.astype(np.float32), size=8 * reach + 1)
    cloth &= ~(thin & (crowd < 0.22))
    # Away with specks and pinholes, and with the one-pixel rim that has the background's colour mixed in.
    cloth = ndimage.binary_opening(cloth, iterations=1)
    cloth = ndimage.binary_closing(cloth, iterations=1)
    labels, count = ndimage.label(cloth)
    if count:
        sizes = ndimage.sum(cloth, labels, range(1, count + 1))
        cloth = np.isin(labels, 1 + np.nonzero(sizes >= max(cloth.size * 0.0002, 40))[0])
    rim = ndimage.binary_erosion(cloth, iterations=1) | (cloth & ndimage.binary_dilation(figure & ~cloth, iterations=2))
    return np.dstack([picture, (rim * 255).astype(np.uint8)])


# ---- the whole way ------------------------------------------------------------------------------------

def _marks(body: sheet.Body, height: int) -> dict:
    """Per view of a picture this high: where the avatar's body is, how near (the depth map the generator is
    held to), which rows are head, and each row's height in metres."""
    fitter = body.fitter
    chin = (fitter.av["neck"][1] + fitter.av["head"][1]) / 2
    names = np.array(SEGMENTS)[fitter.av_vertex_segment]
    hand = np.array([any(word in name for word in ("hand", "thumb", "index", "middle", "ring", "little")) for name in names])
    arm = np.array(["arm" in name for name in names]) & ~hand
    thigh = np.array(["upper_leg" in name for name in names])
    crotch = float(min(fitter.av["left_upper_leg"][1], fitter.av["right_upper_leg"][1]))
    marks = {}
    for view, window in body.windows(height).items():
        if view not in VIEWS:
            continue
        seen = body.seen(view, window)
        hit = seen.triangle >= 0
        low, high = np.percentile(seen.depth[hit], [1, 100])
        depth = np.where(hit, 70 + 185 * np.clip((seen.depth - low) / max(high - low, 1e-6), 0, 1), 0).astype(np.uint8)
        rows = window.top - (np.arange(window.height) + 0.5) / window.scale
        heights = np.repeat(rows[:, None], window.width, axis=1)
        first = fitter.av_triangles[np.maximum(seen.triangle, 0), 0]
        marks[view] = {"body": hit, "depth": depth, "window": window, "height": heights, "head": heights > chin,
                       "face": hit & fitter.av_is_head[first] & (heights > chin + 0.015) & (heights < chin + 0.085)}
        marks[view]["zone"] = _zone(view, window.scale, hit, hit & fitter.av_is_head[first], hit & arm[first], hit & hand[first])
        # Chest to the top of the thighs: where underwear is.
        marks[view]["trunk"] = hit & ((names[first] == "torso") | (thigh[first] & (heights > crotch - 0.06)))
    return marks


def _zone(view: str, scale: float, body: np.ndarray, head: np.ndarray, arm: np.ndarray, hand: np.ndarray) -> np.ndarray:
    """Where a view's picture may show anything at all. The generator fills empty room between the views with
    more views of the figure; outside this the picture is kept white from the start. The room is what clothes
    and hair can need: wide around trunk and legs (skirts, hanging cloth), around the head (hair, ears), below
    the arms (sleeves), and close around the hands."""
    from scipy import ndimage

    def within(mask: np.ndarray, metres: float) -> np.ndarray:
        return ndimage.distance_transform_edt(~mask) <= metres * scale if mask.any() else np.zeros_like(mask)

    trunk = body & ~head & ~arm & ~hand
    side = view in ("left", "right")
    zone = within(body, 0.04) | within(trunk, 0.15 if side else 0.25) | within(head, 0.18)
    if not side and arm.any():
        below = arm.copy()
        for shift in range(2, int(0.14 * scale), 2):
            below[shift:] |= arm[:-shift]
        zone |= within(below, 0.03)
    return zone


def _side_by_side(parts: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(parts, axis=1)


def _split(picture: np.ndarray, marks: dict) -> dict[str, np.ndarray]:
    out, x = {}, 0
    for view in VIEWS:
        width = marks[view]["window"].width
        out[view] = picture[:, x:x + width]
        x += width
    return out


def _cloth_room(mark: dict, rule: dict, near: np.ndarray | None) -> np.ndarray | None:
    """Where a layer's cloth is cut from. Underwear is on the trunk only: what the cutting leaves on arms and legs
    there (a lit rim of skin, a toenail) is not cloth."""
    if near is None or not rule.get("below_neck"):
        return near
    from scipy import ndimage

    reach = max(int(round(rule["near"] * mark["window"].scale)), 1)
    return near & ndimage.binary_dilation(mark["trunk"], iterations=reach)


def _cut_above(rule: dict, body: sheet.Body) -> float | None:
    """The height above which a layer has no cloth: legwear ends below the hips, an under-layer below the neck
    (what is drawn there is the outfit's collar or scarf showing through)."""
    if "below" in rule:
        return rule["below"]
    if rule.get("below_neck"):
        return float(body.fitter.av["neck"][1]) - 0.01
    return None


def _same_legs(clean: dict[str, np.ndarray], marks: dict, low: float, high: float) -> None:
    """The back view's legs take what the front view's wear, mirrored. Tags cannot say which leg wears what and
    how far up, so the two views are drawn differently when the legs differ; seen from behind the body's outline
    is the front's mirrored, so the front's picture fits. The finishing pass then redraws it as a back."""
    body = marks["back"]["body"]
    if clean["back"].shape != clean["front"].shape or body.shape != clean["back"].shape[:2]:
        return
    zone = body & (marks["back"]["height"] > low) & (marks["back"]["height"] < high)
    grown = np.asarray(Image.fromarray((zone * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))) > 127   # the cloth's own thickness
    grown &= (marks["back"]["height"] > low) & (marks["back"]["height"] < high)
    clean["back"][grown] = clean["front"][:, ::-1][grown]


def generate(reference: str | Path, folder: str | Path, settings: dict, profile: Profile, *, kinds=("underwear", "legwear", "outfit"),
             extra_tags: str = "", seed: int = 7, style: str = "", strength: float | None = None, log=print) -> Path:
    """Illustration -> sheet folder: per layer a finished turnaround picture, and the cloth cut out of it.

    `style`: the name of an outfit taught with sheet_learn.learn(); its add-on model is used for the outfit's
    layer (the layers under it are not in the illustration and are drawn without)."""
    options = dict(settings.get("sheet_generator", {}))
    if strength is not None:
        options["lora_strength"] = float(strength)
    learnt = None
    if style:
        from . import sheet_learn
        learnt = dict(options, lora=sheet_learn.lora_file(style))
    comfy = Comfy(options.get("url", "http://127.0.0.1:8188"))
    if not comfy.alive():
        raise RuntimeError(f"ComfyUI is not running at {comfy.url}. Start it (run_comfyui.bat) and try again.")
    folder = Path(folder)
    small, large = int(options.get("height", 1024)), int(options.get("sheet_height", 2048))
    sheet.templates(profile, folder, large, arms_down=sheet.ARMS_DOWN, log=lambda text: None)
    body = sheet.Body(Fitter.avatar_only(profile, log=lambda text: None), sheet.ARMS_DOWN)
    marks, big = _marks(body, small), _marks(body, large)
    from . import sheet_learn
    found = tags(reference, settings, log=log)
    who = character_only(found)
    found = merge_looks(found, sheet_learn.details(reference, style, settings, log=log))
    clothes = clothes_only(found)
    if extra_tags:   # "sheer sleeves, -ninja": the first is added in front, the second taken away
        asked = [tag.strip() for tag in extra_tags.split(",") if tag.strip()]
        away = {tag[1:].strip().lower() for tag in asked if tag.startswith("-")}
        clothes = [tag for tag in asked if not tag.startswith("-")] + [tag for tag in clothes if tag.lower() not in away]
    log(f"Character: {', '.join(who) if who else '(no tags)'}")
    log(f"Outfit: {', '.join(clothes) if clothes else '(no tags)'}")
    maybe = [tag for tag in clothes_only(tags(reference, settings, threshold=0.2, log=lambda text: None)) if tag not in clothes]
    if maybe:
        log(f"Not sure, left out (add with --tags if the outfit has them): {', '.join(maybe)}")
    quality = options.get("quality_tags", QUALITY)
    depth_all = Image.fromarray(_side_by_side([marks[view]["depth"] for view in VIEWS])).convert("RGB")
    head_all = _side_by_side([marks[view]["head"] for view in VIEWS])
    height_all = _side_by_side([marks[view]["height"] for view in VIEWS])
    zone_all = _side_by_side([marks[view]["zone"] for view in VIEWS])
    (folder / "draft").mkdir(parents=True, exist_ok=True)
    illustration = None
    if float(options.get("reference_weight", 0.0)) > 0:
        picture = Image.open(reference).convert("RGBA")
        backdrop = Image.new("RGBA", picture.size, (255, 255, 255, 255))
        backdrop.alpha_composite(picture)
        illustration = backdrop.convert("RGB")

    def text(kind: str, view: str | None, learnt_word: bool = True) -> str:
        # The outfit's made-up word comes first, as in the captions it was learnt with.
        return ", ".join(part for part in (word.get(kind, "") if learnt_word else "", SHEET_TAGS if view is None else VIEW_TAGS[view],
                                           prompts[kind], quality, POSE_TAGS, ", ".join(who)) if part)

    drawn: dict[str, dict[str, np.ndarray]] = {}
    prompts, word, outfit_sheet = {}, {}, None
    for kind in [k for k in ("outfit", "underwear", "leotard", "legwear") if k in kinds]:
        started = time.time()
        rule = LAYER_KINDS[kind]
        prompts[kind] = layer_prompt(kind, clothes)
        mine = options
        if "near" in rule:   # a layer on the body: none of the outfit's hanging parts, nothing sheer over it
            mine = dict(options, negative=NEGATIVE + ", scarf, cape, cloak, see-through, babydoll, negligee, dress, skirt, sleeves, gloves, "
                                                     "choker, collar, neck ribbon, lace, frills, bow, highleg")
        if learnt and kind in ("outfit", "legwear"):
            from . import sheet_learn
            mine = dict(mine, lora=learnt["lora"])
            word[kind] = sheet_learn.word_for(style)
        if outfit_sheet is None or kind == "outfit":
            # From a white picture, painted only where a figure's clothes and hair can be (see _zone).
            room = Image.fromarray((zone_all * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))
            first = comfy.run(_graph(mine, depth_all, text(kind, None), seed, reference=illustration,
                                     start=Image.new("RGB", depth_all.size, (255, 255, 255)), mask=room))
        else:
            # The same character: only the bodies are painted again. (Legwear also keeps the outfit's lower legs.)
            again = ~head_all & zone_all
            if "same_below" in rule:
                again &= height_all > rule["same_below"]
            mask = Image.fromarray((again * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(6))
            start = outfit_sheet.copy()
            if "near" in rule:   # nothing of the outfit's hanging parts is left to be painted on from
                start[~_side_by_side([_near_body(marks[view], rule) | marks[view]["head"] for view in VIEWS])] = 255
            # Without what was learnt: it would paint the outfit's hanging parts back in. (The finishing pass
            # below uses it again, for the look.)
            plain = {key: value for key, value in mine.items() if key != "lora"}
            first = comfy.run(_graph(plain, depth_all, text(kind, None, learnt_word=False), seed, start=Image.fromarray(start), mask=mask))
        first.save(folder / "draft" / f"{kind}_first.png")
        cells = _split(np.asarray(first), marks)
        clean = {view: figure_only(cells[view], marks[view]["body"], marks[view]["zone"])[0] for view in VIEWS}
        if options.get("same_legs", True):
            # The outfit: below the knee. Legwear: all of the legs.
            _same_legs(clean, marks, 0.12, 0.40 if kind == "outfit" else 0.62)
        if kind == "outfit":
            outfit_sheet = _side_by_side([clean[view] for view in VIEWS])
        drawn[kind] = {}
        for view in VIEWS:
            depth = Image.fromarray(big[view]["depth"]).convert("RGB")
            fine = comfy.run(_graph(mine, depth, text(kind, view), seed, start=Image.fromarray(clean[view]),
                                    redraw=float(options.get("redraw_large", 0.35)), enlarge=True))
            drawn[kind][view] = np.asarray(fine)
        log(f"  drawn: {kind} ({time.time() - started:.0f} s)")

    import shutil
    # Layers of an earlier run that were not drawn again stay as they are (so one layer can be redrawn alone).
    kept = {}
    try:
        before = json.loads((folder / "sheet.json").read_text(encoding="utf-8")).get("layers", [])
    except (OSError, ValueError):
        before = []
    for entry in before:
        kind = str(entry.get("folder", "")).partition("_")[2]
        if kind in LAYER_KINDS and kind not in drawn and (folder / entry["folder"]).is_dir():
            kept[kind] = entry
    for old in list(folder.glob("[0-9][0-9]_*")) + list(folder.glob("sheet_[0-9][0-9]_*.png")):
        kind = old.name.partition("_")[2] if old.is_dir() else old.stem.split("_", 2)[2]
        if kind not in kept:
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    layers, bins, number = [], None, 0
    for kind in ("underwear", "leotard", "legwear", "outfit"):
        if kind in kept:
            number += 1
            name, entry = f"{number:02d}_{kind}", dict(kept[kind])
            if entry["folder"] != name:
                (folder / entry["folder"]).rename(folder / name)
                if (folder / f"sheet_{entry['folder']}.png").exists():
                    (folder / f"sheet_{entry['folder']}.png").rename(folder / f"sheet_{name}.png")
                entry["folder"] = name
            layers.append(entry)
            log(f"  kept as it was: {kind}")
            continue
        if kind not in drawn:
            continue
        number += 1
        name = f"{number:02d}_{kind}"
        (folder / name).mkdir(exist_ok=True)
        finished = {}
        for view in VIEWS:
            finished[view], figure = figure_only(drawn[kind][view], big[view]["body"], big[view]["zone"])
            near = _near_body(big[view], LAYER_KINDS[kind])
            if near is not None:   # the finished picture too shows nothing of the outfit's hanging parts
                finished[view][~near & ~big[view]["head"]] = 255
            if view == "front" and bins is None:
                bins = _skin_bins(finished[view], big[view]["face"])
                if bins is None:
                    log("  The face's skin colour could not be read; skin is not cut out of the layers.")
            cloth = cut_out(finished[view], figure, big[view], bins, _cut_above(LAYER_KINDS[kind], body), _cloth_room(big[view], LAYER_KINDS[kind], near))
            Image.fromarray(cloth).save(folder / name / f"{view}.png")
            if view == "left":   # the other side: the same picture mirrored, to be painted over if the sides differ
                Image.fromarray(cloth[:, ::-1]).save(folder / name / "right.png")
        Image.fromarray(_side_by_side([finished[view] for view in VIEWS])).save(folder / f"sheet_{name}.png")
        skirt = any(word in tag for tag in clothes for word in ("dress", "skirt", "kimono", "pelvic curtain", "yukata", "robe"))
        layers.append({"folder": name, "label": LAYER_KINDS[kind]["label"], "blend": "cutout", "prompt": prompts[kind],
                       "loose": ("skirt" if skirt else "auto") if kind == "outfit" else "none"})   # only the outfit can have a skirt
    (folder / "sheet.json").write_text(json.dumps({
        "name": folder.name, "profile": profile.config["name"], "reference": str(reference), "seed": seed, "arms_down": sheet.ARMS_DOWN,
        "layers": layers,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    overview(folder)
    log(f"Sheet written to {folder} — sheet_*.png are the finished pictures; look the layers over (and correct them in a paint "
        f"program) before building.")
    return folder


def recut(folder: str | Path, settings: dict, profile: Profile, log=print) -> Path:
    """Cut the layers' cloth out of the sheet's finished pictures (sheet_*.png) again — after one of them was
    corrected in a paint program, or after the cutting rules changed. Nothing is drawn."""
    folder = Path(folder)
    info = json.loads((folder / "sheet.json").read_text(encoding="utf-8"))
    body = sheet.Body(Fitter.avatar_only(profile, log=lambda text: None), float(info.get("arms_down", sheet.ARMS_DOWN)))
    big, bins = None, None
    for entry in info["layers"]:
        path = folder / f"sheet_{entry['folder']}.png"
        if not path.exists():
            continue
        picture = np.asarray(Image.open(path).convert("RGB"))
        big = big or _marks(body, picture.shape[0])
        kind = entry["folder"].split("_", 1)[-1]
        rule, cleaned = LAYER_KINDS.get(kind, {}), {}
        for view, part in _split(picture, big).items():
            finished, figure = figure_only(part, big[view]["body"], big[view]["zone"])
            near = _near_body(big[view], rule)
            if near is not None:
                finished[~near & ~big[view]["head"]] = 255
            cleaned[view] = finished
            if view == "front" and bins is None:
                bins = _skin_bins(finished, big[view]["face"])
            cloth = cut_out(finished, figure, big[view], bins, _cut_above(rule, body), _cloth_room(big[view], rule, near))
            Image.fromarray(cloth).save(folder / entry["folder"] / f"{view}.png")
            if view == "left":
                Image.fromarray(cloth[:, ::-1]).save(folder / entry["folder"] / "right.png")
        if "near" in rule:
            Image.fromarray(_side_by_side([cleaned[view] for view in VIEWS])).save(path)
        log(f"  cut again: {entry['folder']}")
    return overview(folder)


def overview(folder: str | Path) -> Path:
    """One picture of all layers' cloth over the body, to look a sheet over at a glance."""
    folder = Path(folder)
    info, layers = sheet.load(folder)
    rows = []
    for layer in layers:
        cells = []
        for view in ("front", "left", "back", "right"):
            if view not in layer.images:
                continue
            cloth = Image.fromarray(layer.images[view])
            body = folder / "template" / f"body_{view}.png"
            under = Image.open(body).convert("RGBA").resize(cloth.size) if body.exists() else Image.new("RGBA", cloth.size, (255, 255, 255, 255))
            under.alpha_composite(cloth)
            cells.append(under.convert("RGB").resize((int(cloth.width * 640 / cloth.height), 640)))
        row = Image.new("RGB", (sum(cell.width for cell in cells), 640), (255, 255, 255))
        x = 0
        for cell in cells:
            row.paste(cell, (x, 0))
            x += cell.width
        rows.append(row)
    picture = Image.new("RGB", (max(row.width for row in rows), 640 * len(rows)), (255, 255, 255))
    for index, row in enumerate(rows):
        picture.paste(row, (0, 640 * index))
    picture.save(folder / "overview.png")
    return folder / "overview.png"
