r"""First contact with the describer (kk2vrc\qwen.py): load time, seconds per answer, a few questions.

    python scripts\dev_parts_v3_ask.py [name ...]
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

from kk2vrc import qwen  # noqa: E402

CHARACTERS = {"sample_c": ROOT / "work" / "klein_spike" / "inputs" / "sample_c_char.png",
              "sample_a": Path(r"<REF_IMAGES>/reference_a.png"),
              "sample_b": ROOT / "refs" / "sample_b_ninja.png"}
QUESTIONS = ["Describe the clothes of this character from top to bottom, one garment per line.",
             "Describe only the gloves: colour, length (wrist, forearm, elbow or upper arm), material, trims. If something is not visible say unknown.",
             "Is the legwear the same on both legs? Answer yes or no, then say what each leg has."]

if __name__ == "__main__":
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    names = sys.argv[1:] or ["sample_c"]
    with qwen.Describer(settings["sheet_generator"], log_file=ROOT / "work" / "parts_v3" / "qwen_worker.log") as model:
        print("loaded in", model.loaded_in, model.info)
        for name in names:
            picture = qwen.fit(Image.open(CHARACTERS[name]))
            print("==", name, picture.size)
            for question in QUESTIONS:
                started = time.time()
                answer = model.ask(picture, question, max_tokens=200)
                print(f"-- {question}\n{answer}\n   [{time.time() - started:.1f}s, {model.last}]".replace(answer, answer, 1) if False else f"-- {question}\n{answer}\n   [{time.time() - started:.1f}s, prompt {model.last['prompt_tokens']} tok, wrote {model.last['tokens']} tok, vram peak {model.last['vram_peak_mb']} MB]")
