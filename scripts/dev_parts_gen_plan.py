"""Prints the part list the rules of parts_gen.plan make from the kept tagger readings (work\\parts_pipeline\\tags_<name>.json)."""
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from kk2vrc import parts_gen  # noqa: E402

for who in sys.argv[1:] or ("sample_c", "sample_a", "sample_b"):
    found = json.loads((ROOT / "work/parts_pipeline" / f"tags_{who}.json").read_text(encoding="utf-8"))
    data = parts_gen.plan(found)
    print("==", who)
    for part in data["parts"]:
        print(f"  {part['id']} {part['kind']:9s} {'B' if part['build'] else '-'}{'?' if part['check'] else ' '} L{part['layer']} {part['words']}  | {part['name_ko']}")
    print("  maybe:", data["maybe"])
    print("  unused:", data["unused_tags"])
