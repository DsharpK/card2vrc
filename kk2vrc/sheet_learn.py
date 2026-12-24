"""Teaching the image generator one outfit, from the illustration that shows it.

Tags alone describe an outfit only roughly ("blue dress, obi, fishnets"): the sheet drawn from them shows an
outfit of that kind, not that outfit. A small add-on model (a LoRA) trained on the illustration itself carries
its colours, patterns and cut into the sheet. The training runs on this PC with the kohya scripts; nothing is
sent anywhere, and the scripts are kept from asking the internet for anything.

One picture is little to learn from, so it is shown as several pictures: the whole figure and closer looks at
its parts, each with the tags the local tagger finds in it. All of them begin with the same made-up word, and
that word is what later calls the outfit up.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import sheet_gen

# (left, top, right, bottom) as shares of the figure's bounding box: the whole, and closer looks.
LOOKS = {
    "whole": (-0.04, -0.02, 1.04, 1.02),
    "upper": (0.05, 0.0, 0.95, 0.55),
    "middle": (0.0, 0.22, 1.0, 0.75),
    "lower": (0.05, 0.45, 0.95, 1.02),
    "chest": (0.2, 0.12, 0.8, 0.45),
    "hips": (0.1, 0.35, 0.9, 0.7),
    "legs": (0.2, 0.62, 0.8, 1.02),
}


# Closer looks along the figure's own middle line (hair and hanging cloth widen the box, and the clothes on the
# body stay small in the looks above): (half width, top, bottom) as shares of the figure's height.
TIGHT = {
    "neck": (0.13, 0.14, 0.37),
    "waist": (0.13, 0.26, 0.46),
    "skirt": (0.21, 0.33, 0.66),
    "thighs": (0.14, 0.50, 0.74),
    "feet": (0.11, 0.74, 1.01),
}


def word_for(name: str) -> str:
    """The made-up word that stands for the outfit (letters only, so that it is not read as known words)."""
    letters = "".join(c for c in name.lower() if c.isalnum())
    return f"kk{letters}outfit"


def lora_file(name: str) -> str:
    return f"kk2vrc_{name}.safetensors"


def looks(illustration: str | Path) -> dict[str, Image.Image]:
    """The illustration on white, as the whole figure and closer looks at its parts."""
    picture = Image.open(illustration).convert("RGBA")
    alpha = np.asarray(picture)[..., 3]
    if alpha.min() < 250:
        rows, columns = np.nonzero(alpha > 20)
    else:   # no transparency: what differs from the corner colour is the figure
        pixels = np.asarray(picture.convert("RGB")).astype(np.int32)
        rows, columns = np.nonzero(np.abs(pixels - pixels[0, 0]).sum(axis=2) > 40)
    x0, y0, x1, y1 = columns.min(), rows.min(), columns.max() + 1, rows.max() + 1
    backdrop = Image.new("RGBA", picture.size, (255, 255, 255, 255))
    backdrop.alpha_composite(picture)
    flat = backdrop.convert("RGB")
    out = {}
    for look, (left, top, right, bottom) in LOOKS.items():
        box = (int(x0 + (x1 - x0) * left), int(y0 + (y1 - y0) * top), int(x0 + (x1 - x0) * right), int(y0 + (y1 - y0) * bottom))
        canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (255, 255, 255))
        canvas.paste(flat, (-box[0], -box[1]))
        grow = 1024 / max(canvas.size)
        if grow > 1.0:
            canvas = canvas.resize((int(canvas.width * grow), int(canvas.height * grow)), Image.LANCZOS)
        out[look] = canvas
    # The figure's middle line: the middle of what each row shows, taken over the rows of the trunk and legs.
    solid = alpha > 20 if alpha.min() < 250 else np.abs(np.asarray(picture.convert("RGB")).astype(np.int32) - np.asarray(picture.convert("RGB"))[0, 0]).sum(axis=2) > 40
    middles = [np.median(np.nonzero(solid[row])[0]) for row in range(int(y0 + (y1 - y0) * 0.2), int(y0 + (y1 - y0) * 0.9)) if solid[row].any()]
    axis = float(np.median(middles)) if middles else (x0 + x1) / 2
    high = y1 - y0
    for look, (half, top, bottom) in TIGHT.items():
        box = (int(axis - half * high), int(y0 + high * top), int(axis + half * high), int(y0 + high * bottom))
        canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (255, 255, 255))
        canvas.paste(flat, (-box[0], -box[1]))
        grow = 1024 / max(canvas.size)
        canvas = canvas.resize((int(canvas.width * grow), int(canvas.height * grow)), Image.LANCZOS)
        out[look] = canvas
    return out


def _pictures(folder: Path, name: str) -> Path:
    return folder / "img" / f"10_{word_for(name)}"


def dataset(illustration: str | Path, folder: Path, name: str, settings: dict, log=print) -> Path:
    """The illustration as training pictures with captions. Returns the folder kohya is pointed at."""
    images = _pictures(folder, name)
    if images.exists():
        shutil.rmtree(images)
    images.mkdir(parents=True)
    found = {}
    for look, canvas in looks(illustration).items():
        canvas.save(images / f"{look}.png")
        found[look] = [tag for tag in sheet_gen.tags(images / f"{look}.png", settings, log=log) if tag not in ("transparent background", "tachi-e")]
    # As the tagger gave them, for the drawing: there the whole picture's tags are weighed against these, and a
    # colour that was already taken out here could not speak against a wrong one there.
    (folder / "tags.json").write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    # A piece the tagger gives two colours in different looks is named without one: the pictures show its colour.
    for look, mine in sheet_gen.settle_colours(found).items():
        # The clothes first: they are what is being taught (and what a length limit must not cut off).
        clothes = sheet_gen.clothes_only(mine)
        rest = [tag for tag in mine if tag not in clothes and tag not in ("white background", "simple background")]
        (images / f"{look}.txt").write_text(", ".join([word_for(name)] + clothes + ["white background", "simple background"] + rest), encoding="utf-8")
    log(f"Training pictures: {len(found)} looks at the illustration in {images}")
    return folder / "img"


def details(illustration: str | Path, name: str, settings: dict, log=print) -> dict[str, list[str]]:
    """The tags of each look at the illustration: small things (sheer cloth, a sash, fishnets) are found in the
    closer looks and missed in the whole. As the tagger gave them (not from the captions: those have had their
    disputed colours taken out). Kept beside a learnt outfit's training pictures, else tagged now."""
    kept = Path(settings["work_dir"]) / f"learn_{name}" / "tags.json" if name else None
    if kept and kept.exists():
        return json.loads(kept.read_text(encoding="utf-8"))
    import tempfile
    found = {}
    with tempfile.TemporaryDirectory() as scratch:
        for look, canvas in looks(illustration).items():
            canvas.save(Path(scratch) / f"{look}.png")
            found[look] = [tag for tag in sheet_gen.tags(Path(scratch) / f"{look}.png", settings, log=lambda text: None)
                           if tag not in ("transparent background", "tachi-e")]
    if kept and kept.parent.exists():
        kept.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    return found


def learn(illustration: str | Path, name: str, settings: dict, *, steps: int | None = None, log=print) -> Path:
    """Train the outfit's add-on model and put it where ComfyUI finds it. Returns the file."""
    options = settings.get("sheet_generator", {})
    kohya = Path(options.get("kohya_dir", ""))
    comfy = Path(options.get("comfy_dir", ""))
    python = kohya / ".venv" / "Scripts" / "python.exe"
    script = kohya / "sd-scripts" / "sdxl_train_network.py"
    checkpoint = comfy / "models" / "checkpoints" / options.get("checkpoint", "NoobAI-XL-v1.1.safetensors")
    for needed in (python, script, checkpoint):
        if not needed.exists():
            raise RuntimeError(f"Not found: {needed} (settings: sheet_generator.kohya_dir / comfy_dir / checkpoint)")
    work = Path(settings["work_dir"]) / f"learn_{name}"
    work.mkdir(parents=True, exist_ok=True)
    images = dataset(illustration, work, name, settings, log)
    config = work / "dataset.toml"
    config.write_text(
        "[general]\nenable_bucket = true\ncaption_extension = \".txt\"\nshuffle_caption = false\nkeep_tokens = 1\n"
        "bucket_reso_steps = 64\nbucket_no_upscale = false\n\n[[datasets]]\nresolution = 1024\nbatch_size = 1\n\n"
        f"  [[datasets.subsets]]\n  image_dir = \"{(images / f'10_{word_for(name)}').as_posix()}\"\n  num_repeats = 10\n", encoding="utf-8")
    steps = int(steps or options.get("learn_steps", 500))
    output = work / "out"
    output.mkdir(exist_ok=True)
    command = [
        str(python), str(script), f"--pretrained_model_name_or_path={checkpoint}", f"--dataset_config={config}",
        f"--output_dir={output}", f"--output_name=kk2vrc_{name}", "--save_model_as=safetensors", "--network_module=networks.lora",
        "--network_dim=32", "--network_alpha=16", "--network_train_unet_only", "--optimizer_type=AdamW8bit", f"--learning_rate={float(options.get('learn_rate', 2e-4))}",
        "--lr_scheduler=cosine", "--lr_warmup_steps=20", f"--max_train_steps={steps}", "--mixed_precision=bf16", "--save_precision=fp16",
        "--gradient_checkpointing", "--sdpa", "--cache_latents", "--cache_text_encoder_outputs", "--min_snr_gamma=5", "--seed=42",
        "--max_data_loader_n_workers=1", "--persistent_data_loader_workers",   # else the reader is started anew every round
        "--max_token_length=225",   # the captions are longer than the default 75 tokens, which would cut the clothes off
    ]
    environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONIOENCODING="utf-8")
    log(f"Training for {steps} steps (the generator must not be running: both need the whole graphics card) ...")
    started = time.time()
    with open(work / "train.log", "w", encoding="utf-8", errors="replace") as record:
        done = subprocess.run(command, cwd=kohya / "sd-scripts", env=environment, stdout=record, stderr=subprocess.STDOUT, check=False)
    result = output / f"kk2vrc_{name}.safetensors"
    if done.returncode != 0 or not result.exists():
        tail = (work / "train.log").read_text(encoding="utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"The training failed (see {work / 'train.log'}):\n{tail}")
    target = comfy / "models" / "loras" / lora_file(name)
    shutil.copy2(result, target)
    log(f"Learnt in {time.time() - started:.0f} s: {target}  — draw with: --style {name}")
    return target
