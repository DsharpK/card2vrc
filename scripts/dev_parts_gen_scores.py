"""Raw tagger scores of colour+garment tags for the test characters (is the colour of a garment in there, under the threshold?)."""
import csv
import io
import sys
from pathlib import Path

import numpy as np
import onnxruntime
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from kk2vrc import settings as settings_module, sheet_gen  # noqa: E402

folder = Path(settings_module.load()["tagger_dir"])
session = onnxruntime.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
size = session.get_inputs()[0].shape[1]
rows = list(csv.DictReader(open(folder / "selected_tags.csv", encoding="utf-8")))
WHO = {"sample_c": ROOT / "work/klein_spike/inputs/sample_c_char.png", "sample_a": Path("<REF_IMAGES>/reference_a.png"),
       "sample_b": ROOT / "refs/sample_b_ninja.png"}
words = sys.argv[1:] or ["jacket", "shrug", "shirt", "sailor collar", "leotard", "thighhighs", "footwear", "boots", "gloves", "neckerchief", "dress", "kimono",
                         "scarf", "sleeves", "skirt", "ribbon", "bow", "collar", "socks", "belt", "sash", "legwear"]
for name, path in WHO.items():
    picture = Image.open(path).convert("RGBA")
    canvas = Image.new("RGBA", (max(picture.size),) * 2, (255, 255, 255, 255))
    canvas.alpha_composite(picture, ((canvas.width - picture.width) // 2, (canvas.height - picture.height) // 2))
    pixels = np.asarray(canvas.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.float32)[:, :, ::-1]
    scores = session.run(None, {session.get_inputs()[0].name: pixels[None]})[0][0]
    print("==", name)
    for word in words:
        found = sorted(((float(score), row["name"].replace("_", " ")) for score, row in zip(scores, rows)
                        if row["category"] == "0" and row["name"].replace("_", " ").endswith(" " + word) and row["name"].split("_")[0] in sheet_gen.COLOURS), reverse=True)[:4]
        if found and found[0][0] > 0.01:
            print(f"  {word:14s}", "  ".join(f"{tag} {score:.3f}" for score, tag in found))
