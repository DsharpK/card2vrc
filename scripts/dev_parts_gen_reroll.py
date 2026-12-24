r"""Draws given parts of a test character again with another seed, then tidies (no leak re-rolls).

    python scripts\dev_parts_gen_reroll.py sample_b 5 03 06
"""
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kk2vrc import parts_gen  # noqa: E402
from dev_parts_gen_run import CHARACTERS, OUT  # noqa: E402

name, seed, ids = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
parts_gen.part_layers(CHARACTERS[name], OUT / name, only=ids, seed=seed, tries=3)
print(parts_gen.tidy(CHARACTERS[name], OUT / name))
print(parts_gen.finish(OUT / name))
