"""kk2vrc — Koikatsu card to VRChat outfit package.

    python kk2vrc.py                          open the window
    python kk2vrc.py card.png                 open the window with the card filled in
    python kk2vrc.py card.png --out folder    convert without a window
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
for stream in (sys.stdout, sys.stderr):
    if stream is not None and hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser(description="Koikatsu card -> VRChat outfit .unitypackage")
    parser.add_argument("card", nargs="*", help="card PNG file(s)")
    parser.add_argument("--out", help="output folder; a sub-folder per character is made inside it")
    parser.add_argument("--outfits", help="outfit numbers to convert, e.g. 0,2 (default: all)")
    parser.add_argument("--profile", help="avatar profile name (default: the one in config/settings.json)")
    parser.add_argument("--force-export", action="store_true", help="export from the game again even if an export exists")
    parser.add_argument("--no-preview", action="store_true", help="skip the preview pictures")
    parser.add_argument("--shrink", choices=["ask", "yes", "no"],
                        help="shrink the avatar's body where skin still comes through after the pose check (default: ask)")
    parser.add_argument("--heel", choices=["auto", "flat", "low", "high", "keep"],
                        help="foot shape of the avatar under shoes: auto (flat, unless the shoes were made for a raised heel), "
                             "a fixed state, or keep (never touch the foot). Default: what overrides.json says (auto)")
    parser.add_argument("--no-sway-check", action="store_true",
                        help="skip playing the built outfit with PhysBones to check and mend how hair, skirts and ribbons sway")
    args = parser.parse_args()

    if not args.card or not args.out:
        from kk2vrc import gui
        return gui.run(args.card[0] if args.card else None)

    from kk2vrc import cover, pipeline

    def ask(proposals):
        print(cover.question(proposals))
        try:
            if not sys.stdin or not sys.stdin.isatty():
                raise EOFError
            return input("[y/N] ").strip().lower() in ("y", "yes", "예", "ㅇ")
        except EOFError:  # no keyboard to answer with (a script, a scheduled run)
            print("(물어볼 수 없는 실행 환경이라 사용하지 않습니다. 쓰려면 --shrink yes)")
            return False

    outfits = [int(x) for x in args.outfits.split(",")] if args.outfits else None
    failed = 0
    for card in args.card:
        try:
            result = pipeline.convert(card, args.out, profile_name=args.profile, outfits=outfits,
                                      force_export=args.force_export, previews=not args.no_preview,
                                      shrink=args.shrink, ask_shrink=ask, heel_state=args.heel,
                                      sway_check=not args.no_sway_check)
            print(f"OK  {result['package']}\n    {result['report']}")
            left = [f for f in (result.get("sway") or {}).get("findings", []) if f["kind"] != "inert"]
            if (result.get("sway") or {}).get("error"):
                print("    SWAY NOT CHECKED: see the report")
            elif left:
                print(f"    SWAY: {len(left)} chain finding(s) left, see the report")
        except Exception as error:  # noqa: BLE001 - one bad card must not stop the rest
            failed += 1
            print(f"FAILED  {card}: {error}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
