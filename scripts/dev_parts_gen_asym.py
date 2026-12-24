r"""Experiment P5: can words make the turnaround keep Sample A's two different legs? -> work\parts_pipeline\exp\p5"""
import io, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from PIL import Image
from kk2vrc import klein, parts_gen as pg

folder = ROOT / "work" / "parts_pipeline" / "sample_a"
out = ROOT / "work" / "parts_pipeline" / "exp" / "p5"
out.mkdir(parents=True, exist_ok=True)
ill = Path(r"<REF_IMAGES>/reference_a.png")
data = pg.read_plan(folder)
template, cells = pg.template3(folder)
key = "green"
WORDS = {
 "w1": "legwear that is different on the two legs: a black fishnet thigh-high stocking with a white lace top and garter strap on her right leg only, and a plain opaque black knee-high sock on her left leg only (the left thigh is bare)",
 "w2": "one single black fishnet thigh-high stocking on her right leg and one single plain black knee-high sock on her left leg, with a thigh strap",
}
tail = " The two legs are NOT dressed alike: exactly as in image 2, one leg has a long fishnet stocking and the other leg a short plain sock."
for name, words in WORDS.items():
    listed = [words if p["id"] == "04" else p["words"] for p in pg.built_parts(data)]
    text = pg.TURN_TEXT.format(outfit=", ".join(listed), **pg.tone(key)) + (tail if name == "w1" else "")
    for seed in (1, 2):
        pic = klein.edit(text, [pg.shown(template, key), pg._reference(ill)], template.size, seed)
        res = pg.check(template, pg.seen(template, pic, key), cells, None)
        pic.save(out / f"turn_{name}_s{seed}.png")
        print(name, seed, pg.shift_text(res))
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"name": name, "seed": seed, "instruction": text, "shift": pg.shift_text(res)}, ensure_ascii=False) + "\n")
tiles = [Image.open(out / f"turn_{n}_s{s}.png").resize((904, 512)) for n in WORDS for s in (1, 2)]
sheet = Image.new("RGB", (1808, 1024), "white")
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % 2) * 904, (i // 2) * 512))
sheet.save(ROOT / "work" / "parts_pipeline" / "exp" / "_p5_sample_a_asym.jpg", quality=88)
