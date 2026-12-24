r"""parts v2: the new keys tried on the OLD pictures (copies of work\parts_pipeline\final\<name> in work\parts_v2\_dry\<name>), nothing drawn.

    python scripts\dev_parts_v2_dry.py sample_a sample_b sample_c        fit_parts with the v2 keys of the parts the old run has -> overview
    python scripts\dev_parts_v2_dry.py colours sample_a sample_b sample_c [folder root]
                                                                 what "colour": "auto" would pick for EVERY built part -> _auto_colours_<name>.png
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from kk2vrc import klein, parts, parts_gen  # noqa: E402
from dev_parts_v2_run import CHARACTERS, FINAL, V2, WORK  # noqa: E402  (it also makes stdout UTF-8)


def dry(names) -> None:
    for name in names:
        folder = WORK / "_dry" / name
        if folder.exists():
            shutil.rmtree(folder)
        shutil.copytree(FINAL / name, folder, ignore=shutil.ignore_patterns("0*_*", "1*_*", "sheet.json"))
        shutil.copytree(FINAL / name / "parts", folder / "parts", dirs_exist_ok=True)
        data = parts_gen.read_plan(folder)
        for part in data["parts"]:
            change = V2[name].get(part["id"], {})
            part.update({key: value for key, value in change.items() if key in ("side", "length", "colour")})
        parts_gen.write_plan(folder, data)
        report = parts_gen.fit_parts(folder, CHARACTERS[name])
        print(json.dumps({part: {key: value for key, value in found.items() if key not in ("notes",)} for part, found in report.items()}, ensure_ascii=False))
        parts_gen.turnaround_sides(folder)
        parts_gen.finish(folder)
        parts_gen.sheet_layers(folder, name=f"dry_{name}")


def colours(names, root: Path) -> None:
    for name in names:
        folder = root / name
        illustration = CHARACTERS.get(name) or folder / "parts" / "reference.png"
        template, cells = parts_gen.template3(folder)
        bases = {view: template.crop((x0, 0, x1, template.height)) for view, (x0, x1) in cells.items()}
        plan = {part["id"]: part for part in parts_gen.read_plan(folder)["parts"]}
        rows = []
        for entry in parts.load(folder)["parts"]:
            home = folder / "parts" / entry["folder"]
            if not entry.get("on_body") or not (home / "layer_front.png").is_file():
                continue
            part = {**entry, **{key: plan.get(entry["id"], {}).get(key) for key in ("words", "tags", "kind") if plan.get(entry["id"], {}).get(key)}}
            layers = {view: np.asarray(Image.open(parts_gen._layer_file(home, view)).convert("RGBA")) for view in parts_gen.VIEWS if (home / f"layer_{view}.png").is_file()}
            word = parts_gen.colour_word(part.get("words", ""))
            source = parts_gen.main_colour(layers, word)
            band = parts_gen._band(layers, bases)
            guess = parts_gen.auto_colour(part, illustration, band, None, source) if source is not None and band else {"rgb": None, "why": "empty"}
            drawn = klein.lab_to_rgb(source) if source is not None else None
            far = float(np.linalg.norm(klein.rgb_to_lab(np.array(guess["rgb"])) - source)) if guess["rgb"] else None
            print(f"{name} {entry['id']} word={guess.get('word')} drawn={parts_gen._hex(drawn) if drawn is not None else None} "
                  f"target={parts_gen._hex(guess['rgb']) if guess['rgb'] else None} dE={far and round(far, 1)} band={band and [round(v, 2) for v in band]} "
                  f"candidates={[(c['rgb'], c['share']) for c in guess.get('candidates', [])]}")
            after = {view: parts_gen.recoloured(pixels, source, klein.rgb_to_lab(np.array(guess["rgb"]))) for view, pixels in layers.items()} if guess["rgb"] else None
            rows.append((entry, part, drawn, guess, layers, after, far))
        picture = klein.flat(Image.open(illustration), (30, 32, 40))
        picture.thumbnail((420, 900))
        sheet = Image.new("RGB", (420 + 1500, max(900, 40 + 190 * len(rows))), (38, 42, 52))
        sheet.paste(picture, (0, 0))
        draw = ImageDraw.Draw(sheet)
        font = parts_gen._font(15)
        for index, (entry, part, drawn, guess, layers, after, far) in enumerate(rows):
            y = 20 + 190 * index
            draw.text((440, y), f"{entry['id']} {part.get('words', '')[:70]}", fill=(255, 255, 255), font=font)
            draw.text((440, y + 22), f"word: {guess.get('word')}   dE {far and round(far, 1)}", fill=(200, 200, 200), font=font)
            if drawn is not None:
                draw.rectangle((440, y + 50, 520, y + 130), fill=tuple(int(v) for v in drawn))
                draw.text((440, y + 134), "drawn", fill=(200, 200, 200), font=font)
            if guess["rgb"]:
                draw.rectangle((540, y + 50, 620, y + 130), fill=tuple(guess["rgb"]))
                draw.text((540, y + 134), "auto", fill=(200, 200, 200), font=font)
            x = 640
            for candidate in guess.get("candidates", []):
                rgb = tuple(int(candidate["rgb"][i:i + 2], 16) for i in (1, 3, 5))
                draw.rectangle((x, y + 50, x + 30, y + 80), fill=rgb)
                draw.text((x, y + 84), f"{candidate['share']:.2f}"[1:], fill=(160, 160, 160), font=font)
                x += 36
            x = 960
            for pictures in (layers, after):
                if pictures is None:
                    continue
                front = Image.fromarray(pictures["front"], "RGBA")
                box = front.getchannel("A").getbbox()
                if box:
                    cut = front.crop(box)
                    cut.thumbnail((440, 170))
                    sheet.paste(cut, (x, y + 8), cut)
                x += 460
        out = WORK / f"_auto_colours_{name}{'' if root == FINAL else '_v2'}.png"
        sheet.save(out)
        print(out)


if __name__ == "__main__":
    if sys.argv[1] == "colours":
        words = sys.argv[2:]
        root = FINAL
        if words and Path(words[-1]).is_dir():
            root = Path(words.pop())
        colours(words, root)
    else:
        dry(sys.argv[1:])
