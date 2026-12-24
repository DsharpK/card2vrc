r"""Part 2: Qwen-Image-Edit 2509 (+ 4-step Lightning LoRA) as the drawer, against klein, on the cases klein fails.

    python scripts\dev_parts_v3_qwen_edit.py smoke                 one picture each way, timings
    python scripts\dev_parts_v3_qwen_edit.py cases [case ...]      the test cases, 2 seeds each, both drawers -> work\parts_v3\edit_exp

The graph (ComfyUI's own template image_qwen_image_edit_2509, its "raw latent" variant, with the switch for the 4-step LoRA on):
    UNETLoader(qwen_image_edit_2509_fp8_e4m3fn, default) - LoraLoaderModelOnly(Lightning-4steps, 1.0) - ModelSamplingAuraFlow(shift 3)
        - CFGNorm(strength 1) - KSampler(steps 4, cfg 1.0, euler, simple, denoise 1.0)
    CLIPLoader(qwen_2.5_vl_7b_fp8_scaled, type "qwen_image") - TextEncodeQwenImageEditPlus(prompt, image1..3; NO vae: the node would
        resize every reference to one megapixel) - ReferenceLatent x n (VAEEncode of each picture as given: the template at exactly the
        output size) -> positive; negative = ConditioningZeroOut (not evaluated at cfg 1)
    VAELoader(qwen_image_vae) ; EmptySD3LatentImage(width, height) ; VAEDecode - PreviewImage
"""
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from PIL import Image  # noqa: E402

from kk2vrc import klein, parts_gen  # noqa: E402
from kk2vrc.sheet_gen import Comfy, _b64  # noqa: E402

OUT = ROOT / "work" / "parts_v3" / "edit_exp"
V2 = ROOT / "work" / "parts_v2"
CHARACTERS = {"sample_c": ROOT / "work" / "klein_spike" / "inputs" / "sample_c_char.png",
              "sample_a": Path(r"<REF_IMAGES>/reference_a.png"),
              "sample_b": ROOT / "refs" / "sample_b_ninja.png"}


def graph(instruction: str, references: list, width: int, height: int, seed: int, *, steps: int = 4, cfg: float = 1.0, shift: float = 3.0,
          lora: str | None = "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors", node_scales: bool = False) -> dict:
    jobs = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_edit_2509_fp8_e4m3fn.safetensors", "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "latent": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
    }
    model = ["unet", 0]
    if lora:
        jobs["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": lora, "strength_model": 1.0}}
        model = ["lora", 0]
    jobs["shift"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": model, "shift": float(shift)}}
    jobs["norm"] = {"class_type": "CFGNorm", "inputs": {"model": ["shift", 0], "strength": 1.0}}
    encode = {"clip": ["clip", 0], "prompt": instruction}
    for index, picture in enumerate(references[:3], 1):
        jobs[f"ref{index}"] = {"class_type": "ETN_LoadImageBase64", "inputs": {"image": _b64(klein.flat(picture))}}
        encode[f"image{index}"] = [f"ref{index}", 0]
    if node_scales:
        encode["vae"] = ["vae", 0]
    jobs["pos"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": encode}
    positive = ["pos", 0]
    if not node_scales:
        for index in range(1, len(references[:3]) + 1):
            jobs[f"ref{index}_latent"] = {"class_type": "VAEEncode", "inputs": {"pixels": [f"ref{index}", 0], "vae": ["vae", 0]}}
            jobs[f"ref{index}_pos"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": positive, "latent": [f"ref{index}_latent", 0]}}
            positive = [f"ref{index}_pos", 0]
    if cfg > 1.0:
        jobs["neg"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {**encode, "prompt": ""}}
        negative = ["neg", 0]
        if not node_scales:
            for index in range(1, len(references[:3]) + 1):
                jobs[f"ref{index}_neg"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": negative, "latent": [f"ref{index}_latent", 0]}}
                negative = [f"ref{index}_neg", 0]
    else:
        jobs["neg"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": positive}}
        negative = ["neg", 0]
    jobs["sample"] = {"class_type": "KSampler", "inputs": {"model": ["norm", 0], "positive": positive, "negative": negative, "latent_image": ["latent", 0],
                                                           "seed": int(seed), "steps": int(steps), "cfg": float(cfg), "sampler_name": "euler",
                                                           "scheduler": "simple", "denoise": 1.0}}
    jobs["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}}
    jobs["save"] = {"class_type": "PreviewImage", "inputs": {"images": ["decode", 0]}}
    return jobs


def edit(instruction, references, size, seed, **more) -> tuple[Image.Image, float]:
    started = time.time()
    picture = Comfy(klein.URL).run(graph(instruction, list(references), int(size[0]), int(size[1]), seed, **more), timeout=3600)
    return picture, round(time.time() - started, 1)


def setup(name: str, height: int):
    """(grey template, cells, key, keyed template, illustration reference, turnaround_key of the v2 run) at `height`."""
    folder = V2 / name
    template, cells = parts_gen.template3(folder, height)
    key = json.loads((folder / "parts_gen.json").read_text(encoding="utf-8")).get("key")
    turn = Image.open(folder / "turnaround_key.png").convert("RGB")
    if turn.size != template.size:
        turn = turn.resize(template.size, Image.LANCZOS)
    return folder, template, cells, key, parts_gen.shown(template, key), parts_gen._reference(CHARACTERS[name]), turn


def measure(template, cells, key, picture) -> dict:
    back = parts_gen.seen(template, picture, key)
    result = parts_gen.check(template, back, cells, None)
    cut = parts_gen.cut_views(template, picture, cells, key)
    share = parts_gen._cloth_share(template, cut, cells)
    return {"shift": parts_gen.shift_text(result), "worst": result["shift"], "ok": result["ok"], "cloth": {view: round(value, 3) for view, value in share.items()},
            "unkeyed": back, "cut": parts_gen.on_dark(cut)}


def log(entry: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "log.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def smoke() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for height in (768, 1024):
        folder, template, cells, key, shown, reference, turn = setup("sample_c", height)
        data = parts_gen.read_plan(folder)
        text = parts_gen.TURN_TEXT.format(outfit=parts_gen.outfit_words(data), **parts_gen.tone(key))
        for seed in (1, 2):
            picture, seconds = edit(text, [shown, reference], template.size, seed)
            found = measure(template, cells, key, picture)
            picture.save(OUT / f"smoke_h{height}_s{seed}_key.png")
            found.pop("unkeyed").save(OUT / f"smoke_h{height}_s{seed}.png")
            found.pop("cut").save(OUT / f"smoke_h{height}_s{seed}_cut.png")
            print(f"qwen turnaround sample_c {template.size} seed {seed}: {seconds}s {found}")
            log({"out": f"smoke_h{height}_s{seed}", "drawer": "qwen", "size": template.size, "seed": seed, "seconds": seconds, "text": text, **found})


def part_words(folder: Path, part_id: str, words: str | None = None, sided: bool = False):
    data = parts_gen.read_plan(folder)
    wanted = parts_gen.built_parts(data)
    part = dict(next(item for item in wanted if item["id"] == part_id))
    if words:
        part["words"] = words
    if sided:               # tell the drawer the side instead of "(one on each ...)" as the klein way does
        part["side"] = "both"
    return part, wanted


# name: (character, "turn" or part id, {wording name: words or None for the plan's own})
CASES = {
    "sample_a_legs": ("sample_a", "turn", {
        "same": None,
        "own": "PICTURE_SIDES"}),
    "sample_c_gloves": ("sample_c", "04", {
        "same": None,
        "own": "short black gloves that cover only the hands and end at the wrists; the forearms stay bare"}),
    "sample_b_bandage": ("sample_b", "05", {
        "same": "white bandages wrapped around the upper arm, on her right arm only (her left arm stays bare)",
        "own": "a white bandage wrapped around ONE upper arm only: the arm that is on the left side of the picture in the front view and on the right side of "
               "the picture in the back view. The other arm is completely bare"}),
    "sample_b_rope": ("sample_b", "06", {
        "same": "red-and-white twisted rope tied around the thigh with small tassels, on her right thigh only (her left thigh stays bare)",
        "own": "a red-and-white twisted rope with small tassels tied around ONE thigh only: the thigh that is on the left side of the picture in the front "
               "view and on the right side of the picture in the back view. The other thigh is completely bare"}),
    "sample_a_scarf": ("sample_a", "01", {
        "same": None,
        "own": "a long scarf wound once around the neck: black on the outside, teal green on the inside, with two very long ends hanging down to the knees "
               "whose colour changes from black to purple towards the tips"}),
}
CASES["sample_b_turn"] = ("sample_b", "turn", {"same": None})        # bandage on one arm and rope on one thigh, in the turnaround
CASES["sample_c_turn"] = ("sample_c", "turn", {"same": None})
SAMPLE_A_OWN = ("Image 1 shows the same plain {body} mannequin three times: front view (left), side view (middle), back view (right). Dress all three in the complete "
             "outfit of the character in image 2: {outfit}. IMPORTANT, the two legs are different: her LEFT leg wears a long black thigh-high stocking with a "
             "fishnet band at the top; her RIGHT leg wears only a short black knee-high sock with a fishnet band, and two thin black straps cross the bare right "
             "thigh. In the front view her left leg is the leg on the right side of the picture; in the back view her left leg is the leg on the left side of the "
             "picture. The side view shows her left side, so the long stocking is in front. Only the clothes, not her hair or face. The three mannequins stay "
             "exactly as in image 1: same {body} bodies, same poses, same sizes, same positions, bald {body} heads. Bare parts of the body stay {body}, never "
             "skin-coloured. {ground}")


def cases(names, seeds=(1, 2), height: int = 1024, drawers=("qwen",), labels=None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        who, what, wordings = CASES[name]
        folder, template, cells, key, shown, reference, turn = setup(who, height)
        data = parts_gen.read_plan(folder)
        for label, words in wordings.items():
            if labels and label not in labels:
                continue
            if what == "turn":
                if words == "PICTURE_SIDES":
                    outfit = ", ".join(part["words"] for part in parts_gen.built_parts(data) if part["id"] not in ("04", "09", "10"))
                    text = SAMPLE_A_OWN.format(outfit=outfit, **parts_gen.tone(key))
                else:
                    text = parts_gen.TURN_TEXT.format(outfit=parts_gen.outfit_words(data), **parts_gen.tone(key))
                references = [shown, reference]
            else:
                part, wanted = part_words(folder, what, words, sided=words is not None and "only" in words)
                text = parts_gen._part_text(part, wanted, key)
                references = [shown, reference, turn]
            for drawer in drawers:
                for seed in seeds:
                    stem = f"{name}_{label}_{drawer}_s{seed}"
                    if (OUT / f"{stem}.png").is_file():
                        continue
                    if drawer == "qwen":
                        picture, seconds = edit(text, references, template.size, seed)
                    else:
                        started = time.time()
                        picture = klein.edit(text, references, template.size, seed)
                        seconds = round(time.time() - started, 1)
                    found = measure(template, cells, key, picture)
                    picture.save(OUT / f"{stem}_key.png")
                    found.pop("unkeyed").save(OUT / f"{stem}.png")
                    found.pop("cut").save(OUT / f"{stem}_cut.png")
                    print(f"{stem}: {seconds}s {found}")
                    log({"out": stem, "drawer": drawer, "size": list(template.size), "seed": seed, "seconds": seconds, "text": text, **found})


def sheet(name: str, labels=("same", "own"), drawers=("klein", "qwen"), seeds=(1, 2), cut: bool = False) -> Path:
    """All pictures of a case under each other, half size: edit_exp/_<case>.jpg"""
    from PIL import ImageDraw

    rows = []
    for label in labels:
        for drawer in drawers:
            for seed in seeds:
                path = OUT / f"{name}_{label}_{drawer}_s{seed}{'_cut' if cut else ''}.png"
                if path.is_file():
                    picture = Image.open(path).convert("RGB")
                    picture = picture.resize((picture.width // 2, picture.height // 2))
                    ImageDraw.Draw(picture).text((6, 4), f"{name} / {label} / {drawer} / seed {seed}", fill=(255, 0, 0))
                    rows.append(picture)
    if not rows:
        return None
    out = Image.new("RGB", (max(row.width for row in rows), sum(row.height for row in rows)), "white")
    y = 0
    for row in rows:
        out.paste(row, (0, y))
        y += row.height
    path = OUT / f"_{name}{'_cut' if cut else ''}.jpg"
    out.save(path, quality=88)
    return path


if __name__ == "__main__":
    words = [word for word in sys.argv[2:] if not word.startswith("--")]
    drawers = tuple(next((word[10:].split(",") for word in sys.argv if word.startswith("--drawers=")), ["qwen"]))
    if sys.argv[1] == "smoke":
        smoke()
    elif sys.argv[1] == "cases":
        cases(words or list(CASES), drawers=drawers, labels=next((word[9:].split(",") for word in sys.argv if word.startswith("--labels=")), None))
        for name in words or list(CASES):
            print(sheet(name), sheet(name, cut=True))
