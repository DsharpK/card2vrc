"""kk2vrc_sheet — an outfit from drawings instead of a game card (see kk2vrc/sheet.py).

    python kk2vrc_sheet.py template <sheet folder>              the avatar's body from each side, to draw over
    python kk2vrc_sheet.py draw <illustration> <sheet folder>    a first draft of the layers from the local image generator
    python kk2vrc_sheet.py build <sheet folder> --out <folder>   sheet -> .unitypackage (no AI, about a minute)
    python kk2vrc_sheet.py parts-from <picture> <sheet folder>   an outfit breakdown sheet picture -> parts/ (each part alone, see kk2vrc/parts.py)
    python kk2vrc_sheet.py breakdown <sheet folder>              parts/ -> breakdown.png, the breakdown sheet to check
    python kk2vrc_sheet.py parts <illustration> <sheet folder> [--out <folder>]
                                                                 illustration -> list of parts (stops once so the words can be corrected)
                                                                 -> turnaround -> every part in three views -> breakdown.png -> package
    python kk2vrc_sheet.py parts-sheet <picture> <sheet folder> [--out <folder>]
                                                                 the same from a ready-made breakdown sheet picture
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
for stream in (sys.stdout, sys.stderr):
    if stream is not None and hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")


def _comfy(settings: dict, log=print):
    """Start the local ComfyUI when it is not running. Returns the process we started (to stop afterwards) or None."""
    import subprocess
    import time
    import urllib.request

    options = settings.get("sheet_generator", {})
    url = options.get("url", "http://127.0.0.1:8188")

    def alive() -> bool:
        try:
            urllib.request.urlopen(url + "/system_stats", timeout=3).read()
            return True
        except OSError:
            return False

    if alive():
        return None
    folder = Path(options.get("comfy_dir", ""))
    if not (folder / "main.py").is_file():
        raise RuntimeError(f"ComfyUI 가 켜져 있지 않고 {folder} 에서 찾지도 못했습니다 (settings: sheet_generator.comfy_dir).")
    host, port = url.split("//")[-1].split(":")
    log("ComfyUI 를 켭니다 (끝나면 끕니다).")
    record = open(Path(__file__).resolve().parent / "work" / "comfyui.log", "w", encoding="utf-8", errors="replace")
    process = subprocess.Popen([options.get("comfy_python", sys.executable), "main.py", "--listen", host, "--port", port.strip("/")],
                               cwd=folder, stdout=record, stderr=subprocess.STDOUT)
    started = time.time()
    while time.time() - started < 240:
        if alive():
            return process
        if process.poll() is not None:
            break
        time.sleep(2)
    process.kill()
    raise RuntimeError("ComfyUI 가 켜지지 않았습니다. work\\comfyui.log 를 확인하세요.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Outfit from layered front/back drawings -> VRChat .unitypackage")
    commands = parser.add_subparsers(dest="command", required=True)
    template = commands.add_parser("template", help="write the body pictures a sheet is drawn over")
    template.add_argument("folder")
    template.add_argument("--height", type=int, default=2048)
    draw = commands.add_parser("draw", help="draft the layers from an illustration with the local ComfyUI")
    draw.add_argument("illustration")
    draw.add_argument("folder")
    draw.add_argument("--layers", default="underwear,legwear,outfit", help="of: underwear, leotard, legwear, outfit")
    draw.add_argument("--tags", default="", help="extra tags describing the outfit, comma separated; -tag takes one away")
    draw.add_argument("--strength", type=float, default=None, help="how strongly the learnt outfit is applied (default 0.8)")
    draw.add_argument("--seed", type=int, default=7)
    draw.add_argument("--style", default="", help="name given to 'learn': draw with what was learnt from the illustration")
    learn = commands.add_parser("learn", help="teach the local generator this outfit from the illustration (about 15 minutes, once)")
    learn.add_argument("illustration")
    learn.add_argument("name", help="a short name for the outfit, e.g. sample_a")
    learn.add_argument("--steps", type=int, default=0)
    cut = commands.add_parser("cut", help="cut the layers out of the sheet's finished pictures (sheet_*.png) again")
    cut.add_argument("folder")
    build = commands.add_parser("build", help="make the package from a sheet folder")
    build.add_argument("folder")
    build.add_argument("--out", required=True)
    build.add_argument("--no-preview", action="store_true")
    parts_from = commands.add_parser("parts-from", help="read an outfit breakdown sheet picture into the sheet folder's parts")
    parts_from.add_argument("picture")
    parts_from.add_argument("folder")
    parts_from.add_argument("--no-ocr", action="store_true", help="do not read the text (ids by position, guesses by red ink only)")
    parts_from.add_argument("--fill", default="", help="part ids (01,05) whose pictures are white cloth inside: keep paper-white areas they enclose")
    parts_from.add_argument("--open", default="", help="part ids whose pictures are open inside (a ring): make paper-white areas they enclose transparent")
    breakdown = commands.add_parser("breakdown", help="draw breakdown.png from the sheet folder's parts")
    breakdown.add_argument("folder")
    breakdown.add_argument("--lang", default="ko", choices=("ko", "ja", "en"),
                           help="language of the captions and the footer; part names are the Korean ones for ko, else as written on the sheet")
    breakdown.add_argument("--width", type=int, default=0, help="width of the picture in pixels, 900 or more (default: by the number of parts)")
    for name, text in (("parts", "a character illustration"), ("parts-sheet", "a ready-made outfit breakdown sheet picture")):
        whole = commands.add_parser(name, help=f"{text} -> parts in three views, breakdown.png, turnaround and (with --out) the package")
        whole.add_argument("picture")
        whole.add_argument("folder")
        whole.add_argument("--out", help="folder for the .unitypackage; without it only the pictures are made")
        whole.add_argument("--redo", default="", help="steps or part ids to do again: plan, turnaround, parts, settle, tidy, read, all, 03")
        whole.add_argument("--seed", type=int, default=1)
        whole.add_argument("--name", help="name of the outfit and of the package (default: the sheet folder's name)")
        whole.add_argument("--no-preview", action="store_true")
        whole.add_argument("--profile", help="avatar profile name (default: the one in config/settings.json)")
        if name == "parts":
            whole.add_argument("--no-stop", action="store_true", help="do not stop after writing a new list of parts (unattended; the outfit will be a look-alike)")
            whole.add_argument("--no-describe", action="store_true", help="make the list of parts from the tagger alone (do not ask the local vision-language model)")
    for command in (template, draw, cut):
        command.add_argument("--profile", help="avatar profile name (default: the one in config/settings.json)")
    args = parser.parse_args()

    if args.command in ("parts-from", "breakdown"):     # these need neither the settings nor an avatar
        from kk2vrc import parts
        try:
            if args.command == "parts-from":
                holes = {number.strip().zfill(2): "kept" for number in args.fill.split(",") if number.strip()}
                holes.update({number.strip().zfill(2): "open" for number in args.open.split(",") if number.strip()})
                parts.read_sheet(args.picture, args.folder, use_ocr=not args.no_ocr, holes=holes)
            else:
                parts.compose(args.folder, language=args.lang, width=args.width if args.width else None)
            return 0
        except RuntimeError as error:
            print(f"FAILED  {error}")
            return 1
        except (KeyError, ValueError, TypeError, AttributeError, IndexError, OSError) as error:
            # not meant to happen (parts.py turns what it expects into RuntimeError); still one line, not a traceback
            print(f"FAILED  예상하지 못한 오류입니다 ({type(error).__name__}: {error}). parts.json 을 손으로 고쳤다면 그 부분을 확인하세요.")
            return 1

    from kk2vrc import sheet
    from kk2vrc.pipeline import ROOT, load_settings
    from kk2vrc.profile import Profile

    settings = load_settings()
    try:
        if args.command == "learn":
            from kk2vrc import sheet_learn
            sheet_learn.learn(args.illustration, args.name, settings, steps=args.steps or None)
            return 0
        if args.command == "build":
            result = sheet.convert(args.folder, args.out, previews=not args.no_preview)
            print(f"OK  {result['package']}")
            return 0
        profile = Profile(ROOT / "profiles" / (args.profile or settings["default_profile"]))
        if args.command in ("parts", "parts-sheet"):
            from kk2vrc import parts_gen
            redo = tuple(word.strip() for word in args.redo.split(",") if word.strip())
            if args.command == "parts" and args.no_describe:
                settings = dict(settings, sheet_generator=dict(settings.get("sheet_generator", {}), describe=False))
            started = _comfy(settings)
            try:
                if args.command == "parts":
                    result = parts_gen.from_illustration(args.picture, args.folder, settings, out=args.out, name=args.name, profile=profile, redo=redo,
                                                         seed=args.seed, previews=not args.no_preview, plan_only=not args.no_stop)
                else:
                    result = parts_gen.from_sheet(args.picture, args.folder, settings, out=args.out, name=args.name, profile=profile, redo=redo,
                                                  seed=args.seed, previews=not args.no_preview)
            finally:
                if started is not None:
                    started.terminate()
            for key in ("plan_check", "turnaround", "turnaround_sides", "breakdown", "overview", "package"):
                if result.get(key):
                    print(f"OK  {key}: {result[key]}")
            return 0
        if args.command == "template":
            sheet.templates(profile, args.folder, args.height)
        elif args.command == "cut":
            from kk2vrc import sheet_gen
            sheet_gen.recut(args.folder, settings, profile)
        else:
            from kk2vrc import sheet_gen
            sheet_gen.generate(args.illustration, args.folder, settings, profile, kinds=tuple(k.strip() for k in args.layers.split(",") if k.strip()),
                               extra_tags=args.tags, seed=args.seed, style=args.style, strength=args.strength)
        return 0
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f"FAILED  {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
