"""Development check in the avatar project's OPEN editor: enter play mode, let the avatar's PhysBones run,
measure every swaying chain, take pictures, leave play mode.

    python scripts/dev_play_check.py --out work/pb/live            (the editor must be open and not playing)

Needs unity_scripts/PlayCheck.cs and DevBridge.cs in the project's Assets/_KK2VRC/Editor folder.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from PIL import Image  # noqa: E402

from kk2vrc import settings as settings_module, unity_dev  # noqa: E402

# A chain counts as out of place when it rests this far from where it hangs with no physics.
OFF_SHARE, OFF_METRES, OFF_DEGREES, RESTLESS, SLOW = 0.15, 0.02, 25.0, 0.05, 1.5


def findings(data: dict, outfit_only: bool = True) -> list[dict]:
    out = []
    for chain in data.get("chains", []):
        if outfit_only and not chain["outfit"]:
            continue
        settled, walk = chain["measures"].get("settled", {}), chain["measures"].get("walk", {})
        if settled.get("tip_m", 0) > max(OFF_METRES, OFF_SHARE * chain["length_m"]) or settled.get("bend_deg", 0) > OFF_DEGREES:
            out.append({"chain": chain["name"], "kind": "out of place at rest", "value": settled.get("tip_m", 0)})
        if settled.get("restless_m_s", 0) > RESTLESS:
            out.append({"chain": chain["name"], "kind": "never comes to rest", "value": settled.get("restless_m_s", 0)})
        if walk.get("settle_s", 0) > SLOW:
            out.append({"chain": chain["name"], "kind": "slow to settle after a step", "value": walk.get("settle_s", 0)})
    return out


def table(data: dict, outfit_only: bool = True) -> str:
    lines = [f"{'chain':30s} bones len_m | rest: off_m share bend° turn° m/s | step: peak_m end_m settle_s | pull spring grav immob radius colliders"]
    chains = [c for c in data.get("chains", []) if c["outfit"] or not outfit_only]
    for c in sorted(chains, key=lambda c: -c["measures"].get("settled", {}).get("tip_share", 0)):
        s, w, p = c["measures"].get("settled", {}), c["measures"].get("walk", {}), c["settings"]
        lines.append(f"{c['name'].split('$')[0][:30]:30s} {c['bones']:5d} {c['length_m']:.3f} | {s.get('tip_m', 0):10.3f} {s.get('tip_share', 0):5.2f} "
                     f"{s.get('bend_deg', 0):5.1f} {s.get('turned_deg', 0):5.1f} {s.get('restless_m_s', 0):.3f} | {w.get('peak_m', 0):11.3f} "
                     f"{w.get('end_m', 0):.3f} {w.get('settle_s', 0):8.2f} | {p['pull']:.3f} {p['spring']:6.2f} {p['gravity']:.2f} {p['immobile']:5.2f} "
                     f"{p['radius']:.4f} {len(p['colliders'])}")
    return "\n".join(lines)


def run(out: Path, avatar: str, settle: float = 6.0, timeout: float = 300.0, **options) -> dict:
    project = settings_module.load()["avatar_project"]
    state = unity_dev.request(project, "ping", timeout=30)
    if state.get("playing"):
        raise RuntimeError("The editor is in play mode; leave it first.")
    out.mkdir(parents=True, exist_ok=True)
    unity_dev.request(project, "play_check", timeout=60, avatar=avatar, output=str(out.resolve()), settle_seconds=settle,
                      timeout_seconds=timeout - 30, **options)
    result = out / "play_check.json"
    started = time.time()
    while not result.exists():
        if time.time() - started > timeout:
            raise RuntimeError("The play check did not answer; look at the editor.")
        time.sleep(1.5)
    time.sleep(0.5)
    data = json.loads(result.read_text(encoding="utf-8"))
    if not data.get("ok"):
        raise RuntimeError("The play check failed: " + str(data.get("error"))[:1500])
    for label in ("settled", "after_stop", "end"):
        tiles = [Image.open(out / f"{label}_{view}.png") for view in ("front", "back", "left", "right") if (out / f"{label}_{view}.png").exists()]
        if tiles:
            sheet = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height))
            x = 0
            for tile in tiles:
                sheet.paste(tile, (x, 0))
                x += tile.width
            sheet.resize((sheet.width * 2 // 3, sheet.height * 2 // 3)).save(out / f"{label}.jpg", quality=88)
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--avatar", help="name of the avatar object in the open scene (default: the profile's)")
    parser.add_argument("--settle", type=float, default=6.0)
    parser.add_argument("--all", action="store_true", help="also list the avatar's own chains")
    args = parser.parse_args()
    settings = settings_module.load()
    avatar = args.avatar
    if not avatar:
        config = json.loads((settings_module.ROOT / "profiles" / settings["default_profile"] / "config.json").read_text(encoding="utf-8"))
        avatar = config["avatar_root"]
    data = run(Path(args.out), avatar, settle=args.settle)
    print(table(data, outfit_only=not args.all))
    found = findings(data)
    print(f"\n{len(found)} finding(s)")
    for item in found:
        print(f"  {item['chain'].split('$')[0]:30s} {item['kind']} ({item['value']:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
