r"""Is the describer (kk2vrc\qwen.py) reading pictures properly? Text and shapes drawn here, read back by the model."""
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from kk2vrc import qwen  # noqa: E402

if __name__ == "__main__":
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    font = ImageFont.truetype("arial.ttf", 34)
    text = Image.new("RGB", (784, 560), "white")
    draw = ImageDraw.Draw(text)
    lines = ["The quick brown fox, 47 times,", "jumped over 3 lazy dogs in Busan.", "Invoice No. 8823-K / total 1,290 won", "left glove: wrist / right sock: knee"]
    for index, line in enumerate(lines):
        draw.text((30, 40 + index * 110), line, fill="black", font=font)
    shapes = Image.new("RGB", (784, 560), "white")
    draw = ImageDraw.Draw(shapes)
    draw.rectangle((60, 60, 220, 220), fill=(220, 30, 30))
    draw.ellipse((560, 60, 720, 220), fill=(30, 60, 220))
    draw.polygon([(140, 340), (60, 500), (220, 500)], fill=(30, 160, 60))
    draw.rectangle((560, 340, 720, 500), fill=(240, 200, 20))
    draw.ellipse((330, 220, 450, 340), fill=(0, 0, 0))
    out = ROOT / "work" / "parts_v3" / "describe_exp"
    text.save(out / "_sanity_text.png"), shapes.save(out / "_sanity_shapes.png")
    with qwen.Describer(settings["sheet_generator"], log_file=ROOT / "work" / "parts_v3" / "qwen_worker.log") as model:
        for picture, question in ((text, "Read all the text in this picture, line by line."),
                                  (shapes, "List every shape in this picture with its colour and where it is (top left, top right, centre, bottom left, bottom right)."),
                                  (shapes, "Is there a purple star in this picture? Answer yes or no."),
                                  (shapes, "What is to the right of the red square at the same height? And what is directly below the red square?"),
                                  (shapes, "How many shapes are there?")):
            print("Q:", question, "\nA:", model.ask(picture, question, max_tokens=150), f"({model.last['seconds']}s)")
