"""Developer shortcut: play built outfit prefabs in the builder project with VRChat's own PhysBone code and
report how their chains sway.

    python scripts/dev_sway.py <prefab asset path(s) inside the builder project> --out <folder>
                               [--no-collision] [--no-colliders] [--timeout 900] [--profile name]
                               [--set walk_wait=240 ...]

Writes into the folder: sway_result.json (numbers and findings), sheet.png, per prefab a folder with the
pictures (rest, settled, walk_peak, end x front, back, left) and trace.f32 (every bone on every frame).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from kk2vrc import settings as settings_module, sway  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("prefabs", nargs="+", help="for example Assets/_KK2VRC/SampleA/SampleA_00.prefab")
parser.add_argument("--out", required=True)
parser.add_argument("--no-collision", action="store_true", help="play the chains without their colliders, to compare")
parser.add_argument("--no-compare", action="store_true", help="do not also play the prefab without colliders")
parser.add_argument("--no-colliders", action="store_true", help="do not draw the colliders into the pictures")
parser.add_argument("--timeout", type=int, default=900, help="seconds before Unity is stopped")
parser.add_argument("--profile", default=None)
parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="another value for one of sway.DEFAULTS")
args = parser.parse_args()

changes = {"colliders": not args.no_colliders, "collision": not args.no_collision, "compare": not args.no_compare}
for item in args.set:
    name, _, text = item.partition("=")
    changes[name] = type(sway.DEFAULTS[name])(float(text))
settings = settings_module.load()
out = Path(args.out).resolve()
job = sway.make_job(settings, args.prefabs, out, args.profile, **changes)
result = sway.run(settings, job, out, timeout=args.timeout)

for prefab in result["prefabs"]:
    if prefab.get("twin_of"):
        continue
    timing = prefab["timing"]
    print(f"\n{prefab['name']}: {len(prefab['chains'])} chains, {prefab['columns']} bones, {timing['frames']} frames"
          f" simulated in {timing['seconds']:.1f} s")
    print(f"  frame time {timing['frame_time_min']:.6f}..{timing['frame_time_max']:.6f} s, solver steps per frame"
          f" {timing['executions_min']:g}..{timing['executions_max']:g}, missed frames {timing['missed_frames']},"
          f" frames on fixed time {timing['fixed_time_frames']}" + (f"; {timing['note']}" if timing.get("note") else ""))
    if prefab.get("waits_cut_short"):
        print("  still moving when the longest wait was over: " + ", ".join(prefab["waits_cut_short"]))
    if prefab["missing_bones"]:
        print("  bones of the motions this outfit does not carry: " + ", ".join(prefab["missing_bones"]))
    print(sway.chains_table(prefab))
if result["messages"]:
    print("\nUnity warnings and errors during the check:")
    for message in result["messages"]:
        print(f"  {message['type']} x{message['count']}: {message['text']}")
print("\nFindings, worst first:")
print(sway.findings_table(result["findings"]))
print("\nsheet:", sway.sheet(result, out / "sheet.png"))
print("result:", out / "sway_result.json", f"({result['seconds']:.0f} s in all)")
