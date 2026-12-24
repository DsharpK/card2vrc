r"""Runs parts_gen on the three test characters -> work\parts_pipeline\<name>\ (stage 1: pictures only, no Unity).

    python scripts\dev_parts_gen_run.py sample_c [sample_a sample_b]      the whole pipeline (keeps an existing plan)
    python scripts\dev_parts_gen_run.py sheet                    ready part pictures (work\parts_dev\sample_c\parts) -> layers
    python scripts\dev_parts_gen_run.py settle sample_c           only the second pass (leaks) and the overview
    python scripts\dev_parts_gen_run.py overview sample_c          only the overview again
"""
import io
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from kk2vrc import parts, parts_gen  # noqa: E402

OUT = ROOT / "work" / "parts_pipeline"
TEMPLATE_FROM = ROOT / "work" / "sheet_sample_a_f"
CHARACTERS = {"sample_c": ROOT / "work" / "klein_spike" / "inputs" / "sample_c_char.png",
              "sample_a": Path(r"<REF_IMAGES>/reference_a.png"),
              "sample_b": ROOT / "refs" / "sample_b_ninja.png"}


def main() -> None:
    settings = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    names = sys.argv[1:]
    if names and names[0] == "overview":
        for name in names[1:]:
            print(parts_gen.overview(OUT / name))
        return
    if names and names[0] == "settle":
        for name in names[1:]:
            started = time.time()
            report = parts_gen.settle_leaks(CHARACTERS[name], OUT / name)
            print(json.dumps(report, ensure_ascii=False))
            print(json.dumps(parts_gen.tidy(CHARACTERS[name], OUT / name), ensure_ascii=False))
            print(parts_gen.finish(OUT / name))
            print(f"== settle {name}: {(time.time() - started) / 60:.1f} 분")
        return
    for name in names:
        started = time.time()
        if name == "sheet":
            folder = OUT / "sample_c_sheet"
            parts_gen.prepare(folder, template_from=TEMPLATE_FROM)
            if not (folder / "parts" / "parts.json").is_file():
                shutil.copytree(ROOT / "work" / "parts_dev" / "sample_c" / "parts", folder / "parts")
            parts_gen.dress_from_pictures(folder)
            parts_gen.tidy_sheet(folder)
            parts_gen.stacked(folder).save(folder / "parts_stacked.png")
            print(parts_gen.overview(folder))
        else:
            print(parts_gen.run(CHARACTERS[name], OUT / name, settings, template_from=TEMPLATE_FROM))
        print(f"== {name}: {(time.time() - started) / 60:.1f} 분")


if __name__ == "__main__":
    main()
